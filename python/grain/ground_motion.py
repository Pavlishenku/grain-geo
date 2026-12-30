"""Strong ground motions: reading, processing and measures.

An accelerogram is read from its file (:meth:`MotionRecord.from_file`: AT2 of the PEER database,
SMC of the USGS, or columns of numbers), processed (:class:`GroundMotion`: baseline correction,
Butterworth filter, resampling), then given to a dynamic phase (:meth:`GroundMotion.imposed`).
The motions a phase records are measured by the same class: Fourier and response spectra, Arias'
intensity, significant duration; :func:`transfer_function` compares two of them.

A motion is linear between its samples and the ground at rest at t = 0. SI units: s, Hz, m/s^2.

>>> import math
>>> from grain import ground_motion as gm
>>> rock = gm.GroundMotion(0.01, [math.sin(4 * math.pi * 0.01 * k) for k in range(501)])
>>> round(rock.measures().arias_intensity, 2)   # pi A^2 T / (4 g)
0.4
>>> quake = rock.filtered(gm.Butterworth(low=0.2, high=20.0)).baseline_corrected(degree=2)
>>> quake.imposed().quantity.value
'acceleration'
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from grain._enums import Choice, coerce
from grain._guard import keywords
from grain._norms import call
from grain.errors import ModelError
from grain.geo_dynamics import FloatArray, ImposedMotion, MotionHistory, MotionQuantity, TableSignal
from grain.params import _strict

__all__ = ["RecordFormat", "RecordColumns", "MotionRecord", "Butterworth", "GroundMotion", "FourierSpectrum",
           "ResponseSpectrum", "MotionMeasures", "TransferFunction", "transfer_function"]

class RecordFormat(Choice):
    """The format of a file of ground motion."""

    AT2 = "at2"
    SMC = "smc"
    COLUMNS = "columns"

@_strict
@dataclasses.dataclass(frozen=True)
class RecordColumns:
    """What a plain file of numbers does not say (the headers of AT2 and SMC files do).

    Attributes
    ----------
    quantity : MotionQuantity
        ``ACCELERATION`` (default), ``VELOCITY`` or ``DISPLACEMENT``.
    unit : float
        The unit of the values in SI: 1.0 (default), 9.80665 for g, 0.01 for cm/s^2.
    time_step : float, optional
        Of a file of one column [s]; a file of two gives its times.
    """

    quantity: MotionQuantity = MotionQuantity.ACCELERATION
    unit: float = 1.0
    time_step: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantity", coerce(MotionQuantity, self.quantity, "RecordColumns: quantity"))
        if not (math.isfinite(self.unit) and self.unit != 0):
            raise ModelError(f"RecordColumns: unit must be a finite number other than 0, got {self.unit}")
        if self.time_step is not None and not (math.isfinite(self.time_step) and self.time_step > 0):
            raise ModelError(f"RecordColumns: time_step must be > 0 [s], got {self.time_step}")

@dataclasses.dataclass(frozen=True, eq=False)
class MotionRecord:
    """A record as its file gives it, in SI units.

    Attributes
    ----------
    title : str
        The event and the station, when the file names them.
    format : RecordFormat
        The format recognised.
    quantity : MotionQuantity
        What ``values`` are.
    times : ndarray, shape (n,)
        From 0 [s].
    values : ndarray, shape (n,)
        [m/s^2], [m/s] or [m].
    time_step : float or None
        The step [s]; None: unevenly sampled.
    """

    title: str
    format: RecordFormat
    quantity: MotionQuantity
    times: FloatArray
    values: FloatArray
    time_step: float | None

    def __repr__(self) -> str:
        return (f"<grain.ground_motion.MotionRecord: {self.quantity.value}, {len(self.values)} values to "
                f"t = {self.times[-1]:.4g} s ({self.format.value})>")

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], columns: RecordColumns | None = None) -> MotionRecord:
        """Read a file, its format recognised from its header.

        Parameters
        ----------
        path : path-like
            The file.
        columns : RecordColumns, optional
            For a plain file of numbers: the quantity, its unit and the step.

        Raises
        ------
        grain.ModelError
            Content that is not such a record; the message names the line.
        """
        return cls.from_text(pathlib.Path(path).read_text(encoding="latin-1"), columns)

    @classmethod
    def from_text(cls, content: str, columns: RecordColumns | None = None) -> MotionRecord:
        """Read the content of a file (see :meth:`from_file`).

        Examples
        --------
        >>> from grain import ground_motion as gm
        >>> text = '''PEER STRONG MOTION DATABASE RECORD
        ... EVENT 01/01/00, STATION, 090
        ... ACCELERATION TIME SERIES IN UNITS OF G
        ... NPTS=  3, DT= .0100 SEC
        ... 0.0  0.1 -0.05'''
        >>> r = gm.MotionRecord.from_text(text)
        >>> r.format.value, r.time_step, r.values.round(4).tolist()
        ('at2', 0.01, [0.0, 0.9807, -0.4903])
        """
        o = RecordColumns() if columns is None else columns
        if not isinstance(o, RecordColumns):
            raise ModelError(f"MotionRecord: columns is a RecordColumns or None, got {o!r}")
        raw = call("geo_motion_record", content, o.quantity.value, float(o.unit), o.time_step)
        return cls(title=raw["title"], format=RecordFormat(raw["format"]), quantity=MotionQuantity(raw["quantity"]),
                   times=_array(raw["times"]), values=_array(raw["values"]), time_step=raw["time_step"])

    def motion(self, time_step: float | None = None) -> GroundMotion:
        """The accelerogram, at ``time_step`` [s] or at the step of the record.

        Raises
        ------
        grain.ModelError
            A record of velocity or displacement (:meth:`imposed` takes it), or an unevenly
            sampled one without ``time_step``.
        """
        if self.quantity is not MotionQuantity.ACCELERATION:
            raise ModelError(f"MotionRecord: a record of {self.quantity.value} is not an accelerogram; imposed() gives it "
                             "to a dynamic phase")
        if time_step is None:
            if self.time_step is None:
                raise ModelError("MotionRecord: the record is unevenly sampled: give time_step [s]")
            return GroundMotion(self.time_step, self.values, title=self.title)
        a = call("geo_motion_resampled", self.times, self.values, float(time_step))
        return GroundMotion(float(time_step), a, title=self.title)

    def imposed(self) -> ImposedMotion:
        """The motion of a boundary or of a line, of the quantity recorded."""
        return ImposedMotion(TableSignal(self.times.tolist(), self.values.tolist()), self.quantity)

@_strict
@dataclasses.dataclass(frozen=True)
class Butterworth:
    """A Butterworth filter of gain |H|^2 = 1 / (1 + W^(2 order)).

    ``low`` alone removes the frequencies below it, ``high`` alone those above it, both keep the
    band between them. It is discretised by the bilinear transform, its corners kept exactly.

    Attributes
    ----------
    low, high : float, optional
        The corners [Hz], below 1 / (2 time_step).
    order : int
        1 to 10 (default 4).
    zero_phase : bool
        Applied forwards then backwards (default): no phase shift, the gain is |H|^2 and the
        motion begins before the record; False: once, causal, gain |H|.
    """

    low: float | None = None
    high: float | None = None
    order: int = 4
    zero_phase: bool = True

    def __post_init__(self) -> None:
        if self.low is None and self.high is None:
            raise ModelError("Butterworth: give low, high or both [Hz]")
        for name, v in (("low", self.low), ("high", self.high)):
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ModelError(f"Butterworth: {name} must be > 0 [Hz], got {v}")
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ModelError(f"Butterworth: low must be below high, got {self.low} and {self.high}")
        if isinstance(self.order, bool) or not isinstance(self.order, int) or not 1 <= self.order <= 10:
            raise ModelError(f"Butterworth: order must be an integer from 1 to 10, got {self.order!r}")

class FourierSpectrum(NamedTuple):
    """The Fourier spectrum of a motion, F(f) = integral of a(t) exp(-2 i pi f t) dt.

    Attributes
    ----------
    frequencies : ndarray, shape (n,)
        [Hz], from 0 to 1 / (2 time_step).
    values : ndarray of complex, shape (n,)
        [m/s]; ``abs(values)`` is the amplitude spectrum.
    """

    frequencies: FloatArray
    values: npt.NDArray[np.complex128]

class ResponseSpectrum(NamedTuple):
    """The elastic response spectrum of a motion.

    Attributes
    ----------
    periods : ndarray, shape (n,)
        T [s].
    acceleration : ndarray, shape (n,)
        The pseudo-acceleration S_a = (2 pi / T)^2 max |u| [m/s^2].
    damping : float
        The critical damping ratio of the oscillators [-].
    """

    periods: FloatArray
    acceleration: FloatArray
    damping: float

class MotionMeasures(NamedTuple):
    """The measures of a motion.

    Attributes
    ----------
    peak_acceleration, peak_velocity, peak_displacement : float
        The largest absolute values [m/s^2, m/s, m].
    arias_intensity : float
        I_a = pi / (2 g) integral of a^2 dt [m/s].
    start, end : float
        The times at which 5 % and 95 % of I_a are reached [s].
    cumulated : ndarray, shape (n,)
        I_a(t) at the times of the motion (Husid's curve) [m/s].
    """

    peak_acceleration: float
    peak_velocity: float
    peak_displacement: float
    arias_intensity: float
    start: float
    end: float
    cumulated: FloatArray

    @property
    def significant_duration(self) -> float:
        """The time between 5 % and 95 % of Arias' intensity [s]."""
        return self.end - self.start

class TransferFunction(NamedTuple):
    """The amplification between two motions.

    Attributes
    ----------
    frequencies : ndarray, shape (n,)
        [Hz], those the input holds (its spectrum above a thousandth of its maximum).
    amplification : ndarray, shape (n,)
        |F_output| / |F_input| [-].
    """

    frequencies: FloatArray
    amplification: FloatArray

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class GroundMotion:
    """An acceleration sampled at a constant step, from rest. Every method returns a new object.

    The motion a dynamic phase recorded at a point is ``GroundMotion(dynamics.time_step,
    dynamics.nodes[0].acceleration[:, 0])``, ``dynamics`` being ``PhaseResults.dynamics``.

    Attributes
    ----------
    time_step : float
        [s].
    acceleration : ndarray, shape (n,)
        [m/s^2], the value k at t = k time_step.
    title : str
        A name.

    Examples
    --------
    >>> from grain import ground_motion as gm
    >>> gm.GroundMotion(0.01, [0.0, 1.0, 0.0]).measures().peak_velocity
    0.01
    """

    time_step: float
    acceleration: Sequence[float] | FloatArray
    title: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.time_step) and self.time_step > 0):
            raise ModelError(f"GroundMotion: time_step must be > 0 [s], got {self.time_step}")
        a = _array(self.acceleration)
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
            raise ModelError("GroundMotion: acceleration is a series of at least two finite numbers")
        a.setflags(write=False)
        object.__setattr__(self, "acceleration", a)

    def __repr__(self) -> str:
        return f"<grain.ground_motion.GroundMotion: {len(self.acceleration)} values every {self.time_step:.4g} s>"

    @property
    def times(self) -> FloatArray:
        """The times of the samples [s]."""
        return np.arange(len(self.acceleration), dtype=np.float64) * self.time_step

    def _with(self, acceleration: Any, time_step: float | None = None) -> GroundMotion:
        return GroundMotion(self.time_step if time_step is None else time_step, acceleration, title=self.title)

    def scaled(self, factor: float) -> GroundMotion:
        """The motion multiplied by ``factor`` (0.5: from a rock outcrop to the wave of a
        :class:`grain.geo_dynamics.CompliantBase`)."""
        return self._with(_array(self.acceleration) * float(factor))

    def baseline_corrected(self, degree: int = 2) -> GroundMotion:
        """The motion less the polynomial of ``degree`` (0 to 8) whose displacement fits that of the
        record best, in the least squares.

        The drift that integration draws from a small offset disappears; correcting twice changes
        nothing.

        Examples
        --------
        >>> from grain import ground_motion as gm
        >>> drift = gm.GroundMotion(0.01, [0.02] * 1001)
        >>> round(drift.measures().peak_displacement, 6)
        1.0
        >>> round(drift.baseline_corrected(degree=0).measures().peak_displacement, 6)
        0.0
        """
        return self._with(call("geo_motion_baseline_corrected", self.acceleration, self.time_step, degree))

    def filtered(self, band: Butterworth) -> GroundMotion:
        """The motion through a filter."""
        if not isinstance(band, Butterworth):
            raise ModelError(f"GroundMotion.filtered: a Butterworth, got {band!r}")
        low, high = (None if v is None else float(v) for v in (band.low, band.high))
        return self._with(call("geo_motion_filtered", self.acceleration, self.time_step, band.order, low, high,
                                band.zero_phase))

    def resampled(self, time_step: float) -> GroundMotion:
        """The motion at another step [s], by linear interpolation. Before a longer step, filter out
        the frequencies above 1 / (2 time_step): they would fold into lower ones."""
        return self._with(call("geo_motion_resampled", self.times, self.acceleration, float(time_step)), float(time_step))

    def history(self) -> MotionHistory:
        """The displacement, the velocity and the acceleration at the times of the samples."""
        v, u = call("geo_motion_integrated", self.acceleration, self.time_step)
        return MotionHistory(self.times, _array(u), _array(v), _array(self.acceleration))

    def imposed(self) -> ImposedMotion:
        """The motion of a boundary or of a line of a dynamic phase."""
        return ImposedMotion(TableSignal.sampled(self.time_step, [float(a) for a in self.acceleration]))

    def measures(self) -> MotionMeasures:
        """The peaks, Arias' intensity and the significant duration."""
        raw = call("geo_motion_measures", self.acceleration, self.time_step)
        return MotionMeasures(**{**raw, "cumulated": _array(raw["cumulated"])})

    def fourier_spectrum(self) -> FourierSpectrum:
        """The Fourier spectrum, the motion completed by zeros to a power of two of values.

        Examples
        --------
        >>> import math
        >>> from grain import ground_motion as gm
        >>> a = gm.GroundMotion(1 / 128, [math.sin(2 * math.pi * 5 * k / 128) for k in range(1024)])
        >>> s = a.fourier_spectrum()
        >>> float(s.frequencies[abs(s.values).argmax()]), round(float(abs(s.values).max()), 6)   # T / 2
        (5.0, 4.0)
        """
        f, x = call("geo_motion_fourier_spectrum", self.acceleration, self.time_step)
        return FourierSpectrum(_array(f), np.asarray(x, dtype=np.complex128))

    @keywords
    def response_spectrum(self, periods: Sequence[float] | FloatArray, *, damping: float = 0.05) -> ResponseSpectrum:
        """The pseudo-acceleration response spectrum, by the exact steps of the oscillator under an
        acceleration linear between samples (Nigam and Jennings, 1969).

        Parameters
        ----------
        periods : sequence of float
            T > 0 [s].
        damping : float
            The critical damping ratio, 0 <= damping < 1 (default 0.05).
        """
        T = _array(periods)
        if T.ndim != 1 or len(T) == 0 or not (np.isfinite(T).all() and (T > 0).all()):
            raise ModelError("GroundMotion.response_spectrum: periods are finite numbers > 0 [s]")
        if not 0 <= damping < 1:
            raise ModelError(f"GroundMotion.response_spectrum: damping is a ratio from 0 to 1 (excluded), got {damping}")
        sa = call("response_spectrum_of", self.acceleration, self.time_step, T, float(damping))
        return ResponseSpectrum(T, _array(sa), float(damping))

def transfer_function(input: GroundMotion, output: GroundMotion) -> TransferFunction:
    """The amplification from one motion to another, the ratio of their Fourier spectra.

    Parameters
    ----------
    input, output : GroundMotion
        Of the same step; the shorter one is completed by zeros. A recorded output is to be long
        enough for the ground to be at rest again: what is cut off weighs where the input holds
        little.

    Returns
    -------
    TransferFunction
        |F_output| / |F_input| at the frequencies the input holds.

    Raises
    ------
    grain.ModelError
        Different steps, or a null input.

    References
    ----------
    Kramer, Geotechnical earthquake engineering (1996), 7.2: the transfer function of a soil deposit.

    Examples
    --------
    >>> from grain import ground_motion as gm
    >>> rock = gm.GroundMotion(0.01, [0.0, 1.0, -1.0, 0.5])
    >>> set(gm.transfer_function(rock, rock.scaled(3.0)).amplification.round(9).tolist())
    {3.0}
    """
    if not (isinstance(input, GroundMotion) and isinstance(output, GroundMotion)):
        raise ModelError("transfer_function: input and output are GroundMotion")
    if not math.isclose(input.time_step, output.time_step, rel_tol=1e-9):
        raise ModelError(f"transfer_function: the motions have different steps, {input.time_step} and {output.time_step} s: "
                         "resample one of them")
    f, h = call("geo_motion_transfer_function", input.acceleration, output.acceleration, input.time_step)
    return TransferFunction(_array(f), _array(h))

def _array(values: Any) -> FloatArray:
    return np.array(values, dtype=np.float64)
