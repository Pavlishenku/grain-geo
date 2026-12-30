# A pond of fine tailings: filled in two years, settling under its own weight, then capped with a sand layer.
# How much slurry did the pond receive, and when can it be closed?
from grain import slurry

YEAR = 365 * 86400.0

tailings = slurry.Soil("fine tailings", G_s=2.75, compressibility=slurry.Compressibility(A=3.5, B=-0.21, Z=80.0),
                       permeability=slurry.Permeability(C=3.0e-10, D=4.0))
sand = slurry.Soil("sand", G_s=2.65, compressibility=slurry.Compressibility(A=0.8, B=-0.02, Z=500.0),
                   permeability=slurry.Permeability(C=1e-5, D=3.0))

filling = slurry.Lift(tailings, height=20.0, e_0=5.5, duration=2 * YEAR)
cap = slurry.Lift(sand, height=1.0, e_0=0.78, start=3 * YEAR)
pond = slurry.Deposit([filling, cap])
result = pond.consolidate(20 * YEAR, times=[2 * YEAR, 5 * YEAR])

for years in (2, 5):
    # the last state at that date
    state = [s for s in result.history if s.time <= years * YEAR][-1]
    print(f"{years} years: {state.deposited_height:.1f} m put down, surface at {state.height:.2f} m, "
          f"excess pressure at the base {state.base_excess_pressure / 1e3:.0f} kPa")
print(f"final height: {result.final_height:.2f} m")

# 95 % of the final settlement
final = result.history[-1].deposited_height - result.final_height
closure = next(s for s in result.history if s.time > 3 * YEAR and s.settlement >= 0.95 * final)
print(f"95 % of the settlement after {closure.time / YEAR:.1f} years")

# the same pond on a drainage blanket
drained = slurry.Deposit([filling, cap], drained_base=True).consolidate(20 * YEAR)
closure = next(s for s in drained.history if s.time > 3 * YEAR and s.settlement >= 0.95 * final)
print(f"with a drained base: {closure.time / YEAR:.1f} years")

# the profile at the end of the filling
for p in result.profiles[0].points[::33]:
    print(f"z = {p.elevation:5.2f} m: e = {p.e:.2f}, sigma' = {p.effective_stress / 1e3:5.1f} kPa, u = {p.excess_pressure / 1e3:5.1f} kPa")
