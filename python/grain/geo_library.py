"""A library of materials shared between projects.

A :class:`MaterialLibrary` holds the soils and the materials of the structures under their names,
each with a comment (where its values come from). :meth:`MaterialLibrary.write` keeps it in a file,
:func:`read` brings it back in another project, and :meth:`MaterialLibrary.merge` adds the materials
of a library to another one. The graphical interface reads and writes the same files.

A library holds only materials that a calculation accepts. The parameters of the model of a soil are
kept, those that its model does not use are not.

Examples
--------
>>> import math, pathlib, tempfile
>>> from grain import geo, geo_library
>>> sand = geo.SoilMaterial("Sable", E=30e6, nu=0.3, c=0.0, phi=math.radians(33))
>>> wall = geo.PlateMaterial("Paroi", EA=1.2e10, EI=1.2e8, w=8.3e3)
>>> library = geo_library.MaterialLibrary("Chantier A")
>>> library.add(sand, comment="Essais triaxiaux de 2024")
>>> library.add(wall)
>>> with tempfile.TemporaryDirectory() as folder:
...     file = pathlib.Path(folder, "materiaux.json")
...     library.write(file)
...     other_project = geo_library.read(file)
>>> other_project.soils["Sable"].E, other_project.soils.comment("Sable"), list(other_project.plates)
(30000000.0, 'Essais triaxiaux de 2024', ['Paroi'])
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import pathlib
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Generic, TypeAlias, TypeVar

from grain._enums import Choice, coerce
from grain._norms import call
from grain.errors import ModelError
from grain.geo import (_CONCRETE_RAW, _PM4SILT_RAW, _UBC3D_RAW, AnchorMaterial, Barcelona, BondResistance, CableMaterial, Casm, CasmDilatancy, Concrete,
                       ConcreteAging, ConcreteCreep, ConcreteShrinkage, Creep, CreepMechanism, Drainage, EmbeddedBeamBehaviour, EmbeddedBeamMaterial, Gardner,
                       GeogridMaterial, HardeningSoil, HoekBrown, HydraulicModel, Hypoplastic, HypoplasticClay, IntergranularStrain, JointedRock, JointSet, KelvinUnit,
                       LinearisedVanGenuchten, ModifiedCamClay, NgiAdp, NorSand, Orthotropy, PileInterfaceStiffness,
                       PileResistance, PlateInteraction, PlateMaterial, PlateStrength, Pm4Sand, Pm4Silt,
                       ResidualStrength, RetentionTable, RockCreep, RockMatrix, RockSoftening, RockSwelling, SanisandMs, Saturated, SekiguchiOhta, Shansep, SkinResistance, SmallStrainStiffness, SoftSoil,
                       SoilMaterial, SoilModel, SoilPileResistance, StrainMobilisation, StrengthGrowth, SuctionIncrease, TabulatedPileResistance, TransverseIsotropy,
                       Ubc3dPlm, UnsaturatedStress, VanGenuchten, Viscoelasticity, Viscosity)
from grain.geo_dynamics import RayleighDamping
from grain.geo_thermal import ExponentialFreezing, TableFreezing, ThermalMaterial
from grain.geo_user import UserModel

__all__ = ["MaterialLibrary", "Materials", "NameConflict", "MergeReport", "read"]

AnyMaterial: TypeAlias = SoilMaterial | PlateMaterial | GeogridMaterial | AnchorMaterial | EmbeddedBeamMaterial | CableMaterial
M = TypeVar("M", bound=AnyMaterial)
Fields: TypeAlias = Mapping[str, Any]

class NameConflict(Choice):
    """What becomes of a material whose name is taken by a different one of its kind."""

    KEEP = "keep"
    REPLACE = "replace"
    RENAME = "rename"

@dataclasses.dataclass(frozen=True)
class MergeReport:
    """What a merge has done (:meth:`MaterialLibrary.merge`): a number of materials for each fate.

    Attributes
    ----------
    added : int
        Materials whose name was free.
    identical : int
        Materials already there, with the same values, comment and complements.
    kept, replaced, renamed : int
        Materials whose name was taken by a different one, by :class:`NameConflict`.
    """

    added: int
    identical: int
    kept: int
    replaced: int
    renamed: int

@dataclasses.dataclass(frozen=True)
class _Entry(Generic[M]):
    material: M
    comment: str
    complements: dict[str, Any]

class Materials(Mapping[str, M]):
    """The materials of one kind of a library, by their names, in their order.

    Examples
    --------
    >>> from grain import geo, geo_library
    >>> library = geo_library.MaterialLibrary()
    >>> library.add(geo.GeogridMaterial("Nappe", EA=1e6), comment="Notice du fabricant")
    >>> len(library.geogrids), library.geogrids["Nappe"].EA, library.geogrids.comment("Nappe")
    (1, 1000000.0, 'Notice du fabricant')
    """

    def __init__(self, entries: Mapping[str, _Entry[M]]) -> None:
        self._entries = entries

    def __getitem__(self, name: str) -> M:
        return self._entry(name).material

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Materials({list(self._entries)})"

    def comment(self, name: str) -> str:
        """The comment of a material; empty: none.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        str
        """
        return self._entry(name).comment

    def complements(self, name: str) -> dict[str, Any]:
        """The data that another program attaches to a material, kept as they are in the file: the
        graphical interface has there the parameters of a soil that its model does not hold.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        dict
            A copy.
        """
        return copy.deepcopy(self._entry(name).complements)

    def _entry(self, name: str) -> _Entry[M]:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"no material {name!r} in the library: {list(self._entries)}") from None

class MaterialLibrary:
    """The materials shared between projects, by kind and by name.

    Attributes
    ----------
    name : str
        The name of the library.

    Examples
    --------
    >>> from grain import geo, geo_library
    >>> library = geo_library.MaterialLibrary("Bureau")
    >>> library.add(geo.AnchorMaterial("Tirant", EA=5e8, spacing=2.5))
    >>> library
    MaterialLibrary('Bureau', 1 material)
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._kinds: dict[type, dict[str, _Entry[Any]]] = {kind: {} for kind in _KEYS}

    def __repr__(self) -> str:
        count = sum(len(entries) for entries in self._kinds.values())
        return f"MaterialLibrary({self.name!r}, {count} material{'s' if count > 1 else ''})"

    @property
    def soils(self) -> Materials[SoilMaterial]:
        """The soils."""
        return Materials(self._kinds[SoilMaterial])

    @property
    def plates(self) -> Materials[PlateMaterial]:
        """The materials of the plates."""
        return Materials(self._kinds[PlateMaterial])

    @property
    def geogrids(self) -> Materials[GeogridMaterial]:
        """The materials of the geogrids."""
        return Materials(self._kinds[GeogridMaterial])

    @property
    def anchors(self) -> Materials[AnchorMaterial]:
        """The materials of the anchors."""
        return Materials(self._kinds[AnchorMaterial])

    @property
    def embedded_beams(self) -> Materials[EmbeddedBeamMaterial]:
        """The materials of the embedded beams with bending: piles, grout bodies."""
        return self._embedded(EmbeddedBeamMaterial)

    @property
    def cables(self) -> Materials[CableMaterial]:
        """The materials of the cables; their names differ from those of the embedded beams."""
        return self._embedded(CableMaterial)

    def _embedded(self, kind: type[M]) -> Materials[M]:
        entries = self._kinds[EmbeddedBeamMaterial].items()
        return Materials({name: e for name, e in entries if isinstance(e.material, kind)})

    def add(self, material: AnyMaterial, comment: str = "") -> None:
        """Put a material in the library, under its name.

        Parameters
        ----------
        material : SoilMaterial, PlateMaterial, GeogridMaterial, AnchorMaterial, EmbeddedBeamMaterial or CableMaterial
            Its name is not empty, and no material of its kind has it yet.
        comment : str, optional
            Where its values come from.

        Raises
        ------
        grain.ModelError
            A name that is empty or taken, or a material that a calculation refuses.
        """
        entries = self._entries_of(material)
        if material.name in entries:
            raise ModelError(f"MaterialLibrary: {type(material).__name__} {material.name!r} is already there: remove it first")
        entry = _Entry(material, comment, {})
        _document("", {_kind(material): {material.name: entry}})
        entries[material.name] = entry

    def remove(self, material: AnyMaterial) -> None:
        """Take a material out of the library.

        Parameters
        ----------
        material : SoilMaterial, PlateMaterial, GeogridMaterial, AnchorMaterial, EmbeddedBeamMaterial or CableMaterial
            One of :attr:`soils`, :attr:`plates`, :attr:`geogrids`, :attr:`anchors`, :attr:`embedded_beams` or :attr:`cables`.

        Raises
        ------
        grain.ModelError
            No material of this kind has its name.
        """
        if self._entries_of(material).pop(material.name, None) is None:
            raise ModelError(f"MaterialLibrary: no {type(material).__name__} {material.name!r}")

    def merge(self, other: MaterialLibrary, on_conflict: NameConflict = NameConflict.KEEP) -> MergeReport:
        """Bring the materials of another library into this one.

        Parameters
        ----------
        other : MaterialLibrary
            It is not changed.
        on_conflict : NameConflict
            What becomes of a material whose name is taken by a different one.

        Returns
        -------
        MergeReport

        Examples
        --------
        >>> from grain import geo, geo_library
        >>> mine, theirs = geo_library.MaterialLibrary(), geo_library.MaterialLibrary()
        >>> mine.add(geo.SoilMaterial("Limon", E=11e6))
        >>> theirs.add(geo.SoilMaterial("Limon", E=21e6))
        >>> report = mine.merge(theirs, geo_library.NameConflict.RENAME)
        >>> report.renamed, {name: soil.E for name, soil in mine.soils.items()}
        (1, {'Limon': 11000000.0, 'Limon (2)': 21000000.0})
        """
        rule = coerce(NameConflict, on_conflict, "MaterialLibrary.merge: on_conflict")
        text, count = call("geo_material_library_merge", self._text(), other._text(), rule.value)
        self._kinds = _of_text(text)._kinds
        return MergeReport(**count)

    def write(self, path: str | os.PathLike[str]) -> None:
        """Write the library in a file, which it replaces in one go: a reader never finds it half written.

        Parameters
        ----------
        path : path-like
            The file (JSON).
        """
        text = self._text()
        target = pathlib.Path(path)
        draft = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            draft.write_text(text, encoding="utf-8", newline="")
            if target.exists():
                shutil.copymode(target, draft)
            os.replace(draft, target)
        finally:
            draft.unlink(missing_ok=True)

    def _entries_of(self, material: AnyMaterial) -> dict[str, _Entry[Any]]:
        if _kind(material) not in self._kinds:
            raise ModelError(f"MaterialLibrary: a soil, plate, geogrid, anchor, embedded beam or cable material, got {material!r}")
        return self._kinds[_kind(material)]

    def _text(self) -> str:
        return _document(self.name, self._kinds)

def read(path: str | os.PathLike[str]) -> MaterialLibrary:
    """Read a library of materials from its file.

    Parameters
    ----------
    path : path-like
        A file written by :meth:`MaterialLibrary.write` or by the graphical interface.

    Returns
    -------
    MaterialLibrary

    Raises
    ------
    grain.ModelError
        A file of another kind or of a later version, a field that is unknown or malformed, a material
        that a calculation refuses; the message names the material.

    References
    ----------
    the fields are those of the file of a geotechnical project.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from grain import geo_library
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     file = pathlib.Path(folder, "materiaux.json")
    ...     n = file.write_text('''{"format": "grain_materiaux", "version": 1, "name": "Bureau",
    ...       "geogrid_materials": [{"name": "Nappe", "EA": 1e6, "Np": 5e4}]}''')
    ...     library = geo_library.read(file)
    >>> library.geogrids["Nappe"]
    GeogridMaterial(name='Nappe', EA=1000000.0, Np=50000.0, expansion=0.0)
    """
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ModelError(f"geo_library.read: {os.fspath(path)} is not a text file") from None
    return _of_text(text)

def _kind(material: AnyMaterial) -> type:
    """The class whose list has the material: the file has one for the embedded beams and the cables."""
    return EmbeddedBeamMaterial if isinstance(material, CableMaterial) else type(material)

def _document(name: str, kinds: Mapping[type, Mapping[str, _Entry[Any]]]) -> str:
    """The text of the file, written and checked by the kernel."""
    root: dict[str, Any] = {"format": "grain_materiaux", "version": 1, "name": name}
    for kind, entries in kinds.items():
        root[_KEYS[kind]] = [json.loads(call("geo_material_text", _KEYS[kind], e.material._raw()))
                             | ({"commentaire": e.comment} if e.comment else {})
                             | ({"complements": e.complements} if e.complements else {}) for e in entries.values()]
    return str(call("geo_material_library_read", json.dumps(root, ensure_ascii=False)))

def _of_text(text: str) -> MaterialLibrary:
    root = json.loads(call("geo_material_library_read", text), parse_int=float)
    library = MaterialLibrary(root["name"])
    for kind, key in _KEYS.items():
        for o in root[key]:
            library._kinds[kind][o["name"]] = _Entry(_READERS[kind](o), o.get("commentaire", ""), o.get("complements", {}))
    return library

def _named(fields: Fields, names: Mapping[str, str], *left_out: str) -> dict[str, Any]:
    """The fields by the names of the Python class: ``names`` those that differ."""
    return {names.get(key, key): value for key, value in fields.items() if key not in left_out}

def _inverse(names: Mapping[str, str]) -> dict[str, str]:
    return {kernel: name for name, kernel in names.items()}

def _points(first: Sequence[float], second: Sequence[float]) -> tuple[tuple[float, float], ...]:
    return tuple(zip(first, second, strict=True))

def _rayleigh(o: Fields) -> RayleighDamping:
    return RayleighDamping(o["rayleigh_alpha"], o["rayleigh_beta"])

def _hardening(o: Fields) -> HardeningSoil:
    small = SmallStrainStiffness(o["G0_ref"], o["gamma_07"]) if "G0_ref" in o else None
    return HardeningSoil(**_named(o, {}, "G0_ref", "gamma_07"), small_strain=small)

def _soft_soil(o: Fields) -> SoftSoil:
    creep = Creep(o["mu_star"], o["tau"]) if "mu_star" in o else None
    return SoftSoil(**_named(o, {}, "mu_star", "tau"), creep=creep)

def _hoek_brown(o: Fields) -> HoekBrown:
    softening = _rock_softening(o["adoucissement"]) if "adoucissement" in o else None
    return HoekBrown(**_named(o, {}, "adoucissement") | {"psi_max": math.radians(o["psi_max"])}, softening=softening)

def _rock_softening(o: Fields) -> RockSoftening:
    strength = ResidualStrength(**o["resistance"]) if "resistance" in o else None
    dilatancy = math.radians(o["psi_max"]) if "psi_max" in o else None
    return RockSoftening(o["eta_r"], residual_GSI=o.get("GSI"), residual_strength=strength,
                         residual_dilatancy=dilatancy, band_length=o.get("longueur"))

def _sekiguchi_ohta(o: Fields) -> SekiguchiOhta:
    viscosity = Viscosity(o["alpha_star"], o["reference_rate"]) if "alpha_star" in o else None
    return SekiguchiOhta(**_named(o, {}, "alpha_star", "reference_rate"), viscosity=viscosity)

def _concrete(o: Fields) -> Concrete:
    names = _inverse(_CONCRETE_RAW) | {"nu_skeleton": "nu", "dilatancy": "psi"}
    aging = ConcreteAging(modulus_ratio=o["E_ratio"], strength_ratio=o["f_c_ratio"],
                          strength_growth=StrengthGrowth(o["resistance"].lower()), hydration_time=o["t_hydr"],
                          peak_strains=(o["eps_cp_1h"], o["eps_cp_8h"], o["eps_cp_24h"]))
    return Concrete(**{names[key]: value for key, value in o.items() if key in names}, aging=aging,
                    creep=ConcreteCreep(o["phi_cr"], o["t50_cr"]) if o["phi_cr"] > 0 else None,
                    shrinkage=ConcreteShrinkage(o["eps_shr"], o["t50_shr"]) if o["eps_shr"] > 0 else None)

def _hypoplastic(o: Fields) -> Hypoplastic | HypoplasticClay:
    grains = IntergranularStrain(**o["deformation_intergranulaire"]) if "deformation_intergranulaire" in o else None
    mobilisation = {"aucune": StrainMobilisation.NONE, "isotrope": StrainMobilisation.ISOTROPIC,
                    "verticale": StrainMobilisation.VERTICAL}[o["mobilisation"]]
    if "argile" in o:
        clay = o["argile"]
        density = {"OCR": clay["OCR"]} if "OCR" in clay else {"void_ratio_in_place": o["e_0"]}
        return HypoplasticClay(phi_c=o["phi_c"], lambda_star=clay["lambda_etoile"], kappa_star=clay["kappa_etoile"], N=clay["N"],
                               r=clay["r"], apparent_cohesion=o["p_t"], intergranular=grains, mobilisation=mobilisation, **density)
    void_ratio = "void_ratio_in_place" if o["e_0_donne"] == "en_place" else "void_ratio"
    return Hypoplastic(**_named(o, {"e_0": void_ratio, "p_t": "apparent_cohesion"}, "e_0_donne", "deformation_intergranulaire", "mobilisation"),
                       intergranular=grains, mobilisation=mobilisation)

def _barcelona(o: Fields) -> Barcelona:
    names = {"nu_skeleton": "nu", "e_0": "void_ratio", "p_0_etoile": "saturated_preconsolidation"}
    surface = SuctionIncrease(**o["surface_SI"]) if "surface_SI" in o else None
    return Barcelona(**_named(o, names, "contrainte", "surface_SI", "G"), G=o["G"] or None, suction_increase=surface,
                     stress={"bishop": UnsaturatedStress.BISHOP, "nette": UnsaturatedStress.NET}[o["contrainte"]])

def _casm(o: Fields) -> Casm:
    names = {"lambda": "lambda_", "nu_skeleton": "nu", "e_0": "void_ratio", "m": "flow_constant"}
    return Casm(**_named(o, names, "dilatance"), dilatancy=CasmDilatancy(o["dilatance"]))

_MODELS: dict[str, tuple[SoilModel, str, Callable[[Fields], Any]]] = {
    "hardening_soil": (SoilModel.HARDENING_SOIL, "hardening", _hardening),
    "soft_soil": (SoilModel.SOFT_SOIL, "soft_soil", _soft_soil),
    "cam_clay_modifie": (SoilModel.MODIFIED_CAM_CLAY, "modified_cam_clay",
                         lambda o: ModifiedCamClay(**_named(o, {"lambda": "lambda_"}))),
    "hoek_brown": (SoilModel.HOEK_BROWN, "hoek_brown", _hoek_brown),
    "ngi_adp": (SoilModel.NGI_ADP, "ngi_adp",
                lambda o: NgiAdp(**{key.replace("gamma_f", "failure_strain"): value for key, value in o.items()})),
    "sekiguchi_ohta": (SoilModel.SEKIGUCHI_OHTA, "sekiguchi_ohta", _sekiguchi_ohta),
    "pm4sand": (SoilModel.PM4SAND, "pm4sand", lambda o: Pm4Sand._of_raw(_named(o, {"nu_skeleton": "nu"}))),
    "norsand": (SoilModel.NORSAND, "norsand",
                lambda o: NorSand(**_named(o, {"nu_skeleton": "nu", "lambda": "lambda_", "psi_0": "state_parameter",
                                               "adoucissement_non_draine": "cap_softening"}))),
    "hypoplastique": (SoilModel.HYPOPLASTIC, "hypoplastic", _hypoplastic),
    "barcelone": (SoilModel.BARCELONA, "barcelona", _barcelona),
    "casm": (SoilModel.CASM, "casm", _casm),
    "sanisand_ms": (SoilModel.SANISAND_MS, "sanisand_ms",
                    lambda o: SanisandMs(**_named(o, {"nu_skeleton": "nu", "c_ratio": "c", "e_in": "void_ratio"}))),
    "ubc3d_plm": (SoilModel.UBC3D_PLM, "ubc3d", lambda o: Ubc3dPlm(**_named(o, _inverse(_UBC3D_RAW) | {"cohesion": "c"}))),
    "pm4silt": (SoilModel.PM4SILT, "pm4silt",
                lambda o: Pm4Silt(**_named(o, _inverse(_PM4SILT_RAW) | {"nu_skeleton": "nu"}))),
    "concrete": (SoilModel.CONCRETE, "concrete", _concrete),
    "mohr_coulomb": (SoilModel.MOHR_COULOMB, "", dict),
    "utilisateur": (SoilModel.USER_DEFINED, "", dict),
    "lineaire_elastique": (SoilModel.LINEAR_ELASTIC, "", dict),
    "roche_a_joints": (SoilModel.JOINTED_ROCK, "", dict),
}
_DRAINAGES = {"draine": Drainage.DRAINED, "non_draine_a": Drainage.UNDRAINED_A, "non_draine_b": Drainage.UNDRAINED_B,
              "non_draine_c": Drainage.UNDRAINED_C, "non_poreux": Drainage.NON_POROUS}

def _hydraulic(o: Fields) -> HydraulicModel:
    if o["type"] == "sature":
        return Saturated(o["S_sat"])
    if o["type"] == "van_genuchten":
        return VanGenuchten(**_named(o, {}, "type"))
    if o["type"] == "van_genuchten_linearise":
        return LinearisedVanGenuchten(**_named(o, {}, "type"))
    if o["type"] == "gardner":
        return Gardner(**_named(o, {"alpha_G": "alpha"}, "type"))
    return RetentionTable(**_named(o, {"psi": "suction", "S": "saturation", "k_rel": "relative_permeability"}, "type"))

def _thermal(o: Fields) -> ThermalMaterial:
    freezing: ExponentialFreezing | TableFreezing | None = None
    if "gel" in o:
        f = o["gel"]
        if f["type"] == "table":
            freezing = TableFreezing(_points(f["T"], f["S_u"]), impedance=f["Omega"])
        else:
            freezing = ExponentialFreezing(width=f["w"], freezing_temperature=f["T_f"], residual=f["S_u_res"], impedance=f["Omega"])
    return ThermalMaterial(conductivity=o["lambda_x"], specific_heat=o["c_s"], density=o["rho_s"], conductivity_y=o["lambda_y"],
                           expansion=o["alpha_x"], expansion_y=o["alpha_y"], expansion_z=o["alpha_z"], freezing=freezing)

def _mechanism(o: Fields) -> CreepMechanism:
    return CreepMechanism(rate=o["A"], exponent=o["n"], reference_stress=o["sigma_ref"], activation_energy=o["Q"], threshold=o["seuil"])

def _rock(o: Fields, dip: float) -> TransverseIsotropy:
    return TransverseIsotropy(o["E1"], o["nu1"], o["E2"], o["nu2"], o["G2"], dip=dip)

def _directions(o: Fields) -> dict[str, Any]:
    """The anisotropy of an elastic soil, the rock and the joints of a jointed one."""
    if "anisotropie" in o:
        a = o["anisotropie"]
        dip = math.radians(a["dip"])
        if a["type"] == "isotrope_transverse":
            return {"anisotropy": _rock(a, dip)}
        return {"anisotropy": Orthotropy(**_named(a, {}, "type", "dip"), dip=dip)}
    if o["model"] == "roche_a_joints":
        joints = tuple(JointSet(math.radians(j["dip"]), j["c"], math.radians(j["phi"]), math.radians(j["psi"]),
                                j.get("tensile_strength")) for j in o["joints"])
        m = o.get("matrice")
        matrix = None if m is None else RockMatrix(m["c"], math.radians(m["phi"]), math.radians(m["psi"]), m.get("tensile_strength"))
        return {"jointed_rock": JointedRock(_rock(o["roche_a_joints"], dip=0.0), joints, matrix)}
    return {}

def _soil(o: Fields) -> SoilMaterial:
    model, attribute, reader = _MODELS[o["model"]]
    options = _directions(o)
    if attribute:
        options[attribute] = reader(o[o["model"]])
    if "shansep" in o:
        s = o["shansep"]
        options["shansep"] = Shansep(s["shansep_S"], minimum_strength=s["shansep_s_u_min"], m=s["shansep_m"])
    if "thermique" in o:
        options["thermal"] = _thermal(o["thermique"])
    if "fluage_roche" in o:
        c = o["fluage_roche"]
        second = _mechanism(c["second_mecanisme"]) if "second_mecanisme" in c else None
        options["rock_creep"] = RockCreep(_mechanism(c["mecanisme"]), second, temperature=c["temperature"])
    if "gonflement" in o:
        g = o["gonflement"]
        options["rock_swelling"] = RockSwelling(g["k_q"], g["sigma_q0"], g["A_0"], g["A_el"], g["A_pl"], g["sigma_min"])
    if "viscoelasticite" in o:
        options["viscoelasticity"] = Viscoelasticity([KelvinUnit(u["G"], u["eta"], u.get("K")) for u in o["viscoelasticite"]["elements_kelvin"]])
    if "loi_utilisateur" in o:
        u = o["loi_utilisateur"]
        options["user_model"] = UserModel(u["bibliotheque"], u["parametres"], int(u["modele"]), u["convention"])
    flow = o["ecoulement"]
    return SoilMaterial(
        o["name"], model, gamma_unsat=o["gamma_unsat"], gamma_sat=o["gamma_sat"], E=o["E"], nu=o["nu"], c=o["c"],
        phi=math.radians(o["phi"]), psi=math.radians(o["psi"]), tensile_strength=o["tensile_strength"], K0=o.get("K0"),
        drainage=_DRAINAGES[o["drainage"]], nu_u=o["nu_u"], E_u=o["E_u"] or None, c_inc=o["c_inc"], y_ref=o["y_ref"], OCR=o["OCR"],
        POP=o["POP"], K0_z=o.get("K0_z"), E_inc=o["E_inc"], skempton_B=o.get("skempton_B"), k_x=flow["k_x"], k_y=flow["k_y"],
        hydraulic=_hydraulic(flow["modele_hydraulique"]), porosity=flow["porosity"], permeability_change_index=flow.get("c_k"),
        rayleigh=_rayleigh(o), **options)

def _plate(o: Fields) -> PlateMaterial:
    strength = None
    if o["elastoplastic"]:
        interaction = PlateInteraction.ELLIPSE if o["interaction"] == "ellipse" else PlateInteraction.DIAMOND
        strength = PlateStrength(o.get("Mp", math.inf), o.get("Np_c", math.inf), o.get("Np_t", math.inf), interaction)
    return PlateMaterial(o["name"], o["EA"], o["EI"], nu=o["nu"], w=o["w"], strength=strength, EA2=o.get("EA2"),
                         rayleigh=_rayleigh(o), expansion=o["dilatation"], thermal_thickness=o.get("d_T"))

def _geogrid(o: Fields) -> GeogridMaterial:
    return GeogridMaterial(o["name"], o["EA"], o.get("Np", math.inf), o["dilatation"])

def _anchor(o: Fields) -> AnchorMaterial:
    return AnchorMaterial(o["name"], o["EA"], o["spacing"], F_max_tension=o.get("F_max_t", math.inf),
                          F_max_compression=o.get("F_max_c", math.inf), F_residual_tension=o.get("F_res_t"),
                          F_residual_compression=o.get("F_res_c"),
                          force_elongation=_points(o.get("allongements", ()), o.get("forces", ())), expansion=o["dilatation"])

def _skin_resistance(o: Fields) -> SkinResistance:
    limit = PileResistance(**{name: o.get(name, math.inf) for name in ("T_max_head", "T_max_foot", "F_max")})
    law = o.get("frottement", "lineaire")
    if law == "table":
        return TabulatedPileResistance(_points(o["distances"], o["T_max_table"]), limit.F_max)
    if law == "sol":
        return SoilPileResistance(o.get("R_inter", 1.0), limit)
    return BondResistance(o["c_adherence"], math.radians(o["phi_adherence"]), limit.F_max) if law == "adherence" else limit

def _embedded_beam(o: Fields) -> EmbeddedBeamMaterial | CableMaterial:
    stiffness = PileInterfaceStiffness(o.get("R_S"), o.get("R_N"), o.get("K_F"))
    if o["comportement"] == "cable":
        return CableMaterial(o["name"], o["E"], o["A"], o["D"], _skin_resistance(o), spacing=o["spacing"],
                             F_max_tension=o.get("N_max_t", math.inf), F_max_compression=o.get("N_max_c", math.inf),
                             stiffness=stiffness, gamma=o["gamma"], rayleigh=_rayleigh(o), expansion=o["dilatation"])
    pile = o["comportement"] == "pieu"
    return EmbeddedBeamMaterial(o["name"], o["E"], o["A"], o["I"], o["D"], spacing=o["spacing"], nu=o["nu"], gamma=o["gamma"],
                                resistance=_skin_resistance(o),
                                stiffness=stiffness,
                                behaviour=EmbeddedBeamBehaviour.PILE if pile else EmbeddedBeamBehaviour.GROUT_BODY,
                                rayleigh=_rayleigh(o), expansion=o["dilatation"])

_KEYS: dict[type, str] = {SoilMaterial: "materials", PlateMaterial: "plate_materials", GeogridMaterial: "geogrid_materials",
                          AnchorMaterial: "anchor_materials", EmbeddedBeamMaterial: "embedded_materials"}
_READERS: dict[type, Callable[[Fields], AnyMaterial]] = {SoilMaterial: _soil, PlateMaterial: _plate, GeogridMaterial: _geogrid,
                                                         AnchorMaterial: _anchor, EmbeddedBeamMaterial: _embedded_beam}
