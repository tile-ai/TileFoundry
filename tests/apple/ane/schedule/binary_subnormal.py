# RUN: evaluate %s:Samples %s:Measured
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE

# CASE0_IMAGE: abf8416b20468ea35d2a6360b3e3601765d6f1f7cf4f3ab7fa97955c04032594

from tests.apple.ane.schedule.Inputs.binary_subnormal import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import ane


@module(entry="run", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Samples:
    affine = Program

    @func
    def run():
        blank = tf.zeros(Tensor[(1, 32, 1, 64), "f16"])
        x = tf.stack(
            (
                tf.cast(0.564453125, "f16"),
                tf.cast(1.04296875, "f16"),
                tf.cast(-0.9853515625, "f16"),
                tf.cast(0.25634765625, "f16"),
                tf.cast(0.7255859375, "f16"),
                tf.cast(-0.008758544921875, "f16"),
            ),
            axis=0,
        )
        x = tf.insert_slice(blank, tf.reshape(x, (1, 1, 1, 6)), (0, 0, 0, 0))
        gain = tf.stack(
            (
                tf.cast(9.381771087646484e-05, "f16"),
                tf.cast(2.9802322387695312e-05, "f16"),
                tf.cast(-1.8537044525146484e-05, "f16"),
                tf.cast(-0.00015819072723388672, "f16"),
                tf.cast(-6.961822509765625e-05, "f16"),
                tf.cast(0.00511932373046875, "f16"),
            ),
            axis=0,
        )
        gain = tf.insert_slice(blank, tf.reshape(gain, (1, 1, 1, 6)), (0, 0, 0, 0))
        bias = tf.stack(
            (
                tf.cast(1.9669532775878906e-06, "f16"),
                tf.cast(0.00010961294174194336, "f16"),
                tf.cast(-0.0002980232238769531, "f16"),
                tf.cast(0.00011438131332397461, "f16"),
                tf.cast(-8.696317672729492e-05, "f16"),
                tf.cast(0.0021038055419921875, "f16"),
            ),
            axis=0,
        )
        bias = tf.insert_slice(blank, tf.reshape(bias, (1, 1, 1, 6)), (0, 0, 0, 0))
        return affine(x, gain, bias)


@module(entry="run", target=cpu.Target())
class Measured:
    @func
    def run():
        blank = tf.zeros(Tensor[(1, 32, 1, 64), "f16"])
        measured = tf.stack(
            (
                tf.cast(5.4955482482910156e-05, "f16"),
                tf.cast(0.00014078617095947266, "f16"),
                tf.cast(-0.0002796649932861328, "f16"),
                tf.cast(7.37905502319336e-05, "f16"),
                tf.cast(-0.00013756752014160156, "f16"),
                tf.cast(0.0020580291748046875, "f16"),
            ),
            axis=0,
        )
        measured = tf.insert_slice(blank, tf.reshape(measured, (1, 1, 1, 6)), (0, 0, 0, 0))
        return measured
