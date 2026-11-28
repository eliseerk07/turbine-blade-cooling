# Turbine Blade Cooling and Its Impact on Turbofan Efficiency

A computational study of film cooling, thermal barrier coatings and the cooling-air penalty in modern turbofan engines. Independent portfolio report by Elisee Kohou, BEng (Hons) Aerospace Engineering, Brunel University London, November 2026.

The full report (about 10,300 words, with references and appendices) is in [`report/`](report/).

## What this project does

High-pressure turbines run in gas hotter than the melting point of the blades. They survive because of cooling, and that cooling takes air away from the cycle. This project looks at how much that costs and where the limits are, with four models written in Python:

| Model | Report section | File |
|---|---|---|
| Real-cycle turbofan with a cooling-air penalty | 5 | [`code/cycle_model.py`](code/cycle_model.py) |
| 2D lattice-Boltzmann CFD of slot film cooling | 6 | [`code/film_lbm.py`](code/film_lbm.py), [`code/film_lbm2.py`](code/film_lbm2.py) |
| Heat flow through a cooled, coated blade wall | 7 | [`code/blade_wall.py`](code/blade_wall.py) |
| Machine learning surrogate trained on the CFD results | 10 | [`code/surrogate.py`](code/surrogate.py) |

## Main findings

- At a turbine entry temperature of 1,900 K, an engine with superalloy blades and thermal barrier coatings needs about 19% of its core air for cooling and burns about 8% more fuel at cruise than it would without a cooling penalty.
- Raising the allowable metal temperature by 200 K, as ceramic matrix composites promise, halves the cooling air and cuts fuel burn by 4.7%.
- Film effectiveness rises with blowing ratio, with sharply diminishing returns per unit of coolant. Jet lift-off starts at high blowing ratios.
- The CFD is grid-independent to within about 1%. It matches the decay rate of a published film-cooling correlation (Goldstein, 1971) to within 0.02 in the decay exponent, but sits 21 to 36% below it in absolute level because of its low Reynolds number.
- Internal cooling, film cooling and coatings together bring the blade metal down from 1,575 K to about 1,330 K.
- A surrogate model given one physics-based input was about 2.5 times more accurate than one without. A purely data-driven neural network failed outside its training data.

## Running the code

Python 3 with NumPy and scikit-learn.

```bash
pip install -r requirements.txt
cd code
python cycle_model.py       # cooling-air penalty and TSFC against turbine entry temperature
python blade_wall.py        # metal temperature against coating thickness
python film_lbm.py          # film cooling CFD, about four minutes per case
python film_lbm2.py fine 1.0 1.5 35   # case name, blowing ratio, grid scale, angle
```

`film_lbm2.py` imports from `film_lbm.py`, so keep them in the same folder. `surrogate.py` expects the film effectiveness data from the CFD runs, as described in the comments at the bottom of the file.

## Figures

The figures from the report are in [`figures/`](figures/), numbered in the order they appear (fig01 is Figure 1, and so on).

## Limitations

The CFD is two-dimensional and runs at a much lower Reynolds number than a real engine, so it shows trends and not design-ready numbers. The cycle model is a simplified real-cycle model. Section 12 of the report covers these in full.

## Author

Elisee Kohou. MSc Artificial Intelligence, Brunel University London.
