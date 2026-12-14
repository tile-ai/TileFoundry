"""Type inference, access, cost and evaluation shared by the AMX Ops.

Physical register state is internal scratch. Public operands remain typed logical
fragments. Their operand addresses locate bytes in the C emulator's scratch state.
"""

from tilefoundry import utils
from tilefoundry.interfaces import access, cost, evaluator, schedule, typeinfer
from tilefoundry.ir import expr

from .common import access as common_access
from .common import check_types, emulator, encode, infer, operand_addresses
from .common import cost as common_cost


def byte_addresses(binding, count, nbytes):
    """Expand typed element starts, with genuine circular X/Y addressing."""
    bank = binding["bank"]
    offsets = tuple(binding["offsets"])
    if len(offsets) != count:
        raise ValueError("AMX address element count differs from logical operand")
    for start in offsets:
        if not isinstance(start, int):
            raise TypeError("AMX address offsets must be integer byte addresses")
        for lane in range(nbytes):
            address = start + lane
            yield address % 512 if bank in ("x", "y") else address


def evaluate(ctx):
    op = ctx.op
    types = tuple(value.type for value in ctx.args)
    check_types(op, types)
    bindings = operand_addresses(op, types)
    params = schedule.call_params(op, len(ctx.args))
    roles = tuple(p.name for p in params)
    values = dict(zip(roles, ctx.args, strict=True))
    if set(bindings) != set(roles):
        raise ValueError("AMX operand addresses must describe every logical operand")
    registers = bytearray(5120)
    view = memoryview(registers)
    banks = {
        "x": view[:512],
        "y": view[512:1024],
        "z": view[1024:],
        "memory": bytearray(4096),
        "lifecycle": bytearray(1),
    }
    assigned = {}
    addresses = {}
    read_roles = {p.name for p in params if p.effect & expr.MemoryEffect.READ}
    for role, value in values.items():
        if value.data.device.type != "cpu":
            raise ValueError("AMX Python evaluation requires CPU logical operands")
        if value.data.dtype != evaluator.to_torch_dtype(value.type.dtype):
            raise TypeError("AMX tensor data dtype differs from declared arithmetic dtype")
        nbytes = value.type.dtype.bit_width // 8
        locations = tuple(byte_addresses(bindings[role], value.data.numel(), nbytes))
        bank_name = bindings[role]["bank"]
        if bank_name not in banks:
            raise ValueError(f"AMX address selects unknown bank {bank_name}")
        bank = banks[bank_name]
        raw = value.data.contiguous().view(utils.torch.uint8).reshape(-1).tolist()
        if len(raw) != len(locations):
            raise ValueError("AMX address byte count differs from logical operand")
        for address, byte in zip(locations, raw, strict=True):
            if not 0 <= address < len(bank):
                raise IndexError("AMX logical fragment lies outside scratch capacity")
            if role not in read_roles:
                continue
            key = (bank_name, address)
            if key in assigned and assigned[key] != byte:
                raise ValueError(f"AMX operands disagree at overlapping physical byte {key}")
            assigned[key] = byte
            bank[address] = byte
        addresses[role] = locations
    if op.mnemonic == "SET":
        if banks["lifecycle"][0]:
            raise RuntimeError("AMX is already enabled")
        banks["lifecycle"][0] = 1
    elif op.mnemonic == "CLR":
        banks["lifecycle"][0] = 0
    else:
        emulator.emulate(op.mnemonic, op.generation, encode(op), registers, banks["memory"])
    writes = tuple(op.writes)
    for role in writes:
        value = values[role]
        bank = banks[bindings[role]["bank"]]
        raw = [bank[address] for address in addresses[role]]
        data = utils.torch.tensor(raw, dtype=utils.torch.uint8).view(value.data.dtype).reshape(value.data.shape)
        value.data.copy_(data)
    return values[writes[0]] if writes else None


def register_semantics(ops):
    """Register inference, access, cost and evaluation for the Ops of one module."""
    for op in ops:
        typeinfer.register(op)(infer)
        access.register_relation(op)(common_access)
        cost.register(op)(common_cost)
        evaluator.register(op)(evaluate)


__all__ = ["evaluate", "register_semantics"]
