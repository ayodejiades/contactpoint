# Finding the contact point in WaveMode force curves

Entry for challenges [1.15 (contact point detection)](docs/1.15_summary.md) and
[1.14 (force curve reconstruction)](docs/1.14_summary.md) of the Machine Learning for
Microscopy Hackathon 3, using Nanosurf's polymer data.

In WaveMode the tip taps the surface thousands of times a second and keeps ringing after
each tap. The ringing hides the moment the next tap starts. We remove it by inverting the
cantilever's equation of motion with the stiffness, resonance and Q stored in each file,
then a small neural network reads the contact point from the clean force curve. It is
trained on a simulation of the vibrating tip, where the true contact point is known.

![A real curve before and after removing the ringing](figures/ringing.png)

## Earlier work

This extends the force formula in Nanosurf's WaveMode paper (arXiv 2506.16226) by adding the
cantilever's own motion. Inverting cantilever dynamics and finding contact points with neural
networks are both established. [docs/valency.md](docs/valency.md) lists the closest papers,
found with the Valency MCP.

## Results

Median error in tip height on 3,000 simulated taps with a known contact point:

| Method | SBS-PS | PS-LDPE |
|---|---|---|
| Turning point of deflection | 56.4 nm | 148.1 nm |
| Threshold, best setting | 17.2 nm | 40.4 nm |
| Ringing removed, force minimum | 8.1 nm | 19.7 nm |
| Network on raw deflection | 2.4 nm | 6.2 nm |
| **Ringing removed, then network** | **1.9 nm** | **3.1 nm** |

With noise and leftover ringing recorded by the real instrument added to the simulated
taps, our error is 1.7 nm and 3.8 nm (threshold 18.5 and 39.2). With the probe constants
wrong by a few percent and twice the noise it is 2.2 and 3.2 nm.

Real curves have no known answer, so we compare the forward and backward scans of the same
line. Correlation between the two readings is 0.80 (SBS-PS) and 0.77 (PS-LDPE). The
threshold, at whichever setting agrees best, gets 0.76 and 0.52. Where a curve has a sharp
attraction dip, we sit a median 0.55 and 0.99 us from it, the threshold 2.0 and 5.0 us
(`crosscheck.py`).

## Faster tapping, in simulation

Nanosurf's paper puts the practical tapping limit near 10% of the probe's resonance, because
of ringing. In simulation on the SBS-PS probe, our error at 20% is 2.9 nm and at 30% 4.7 nm,
against 35 and 30 nm for the threshold at its best setting. This assumes a faster digitiser,
so that each tap keeps 300 samples, and it has not been tried on the instrument.

![Error against tap rate](figures/speed.png)

## Run it

Python 3.12 and `curl`. No GPU.

```bash
pip install -r requirements.txt
python -m contact.fetch sbs_ps 8          # reads only the lines it needs from Nanosurf's Drive
python -m contact.fetch ps_ldpe_106 8
python detect.py sbs_ps                   # about 2 minutes on a laptop
python detect.py ps_ldpe_106              # about 4 minutes
python compress.py sbs_ps                 # challenge 1.14
python compress.py ps_ldpe_106
python crosscheck.py                      # real curves against the attraction dip
python speed.py                           # faster tapping, simulation only
python figures.py
```

The raw files are 90 MB and 690 MB. `contact/remote.py` reads single scan lines out of them
over HTTP, so a slow connection is enough. The data belong to Nanosurf and are not copied
into this repository.

| File | What it does |
|---|---|
| `contact/wavemode.py` | the vibrating-tip simulator and the ringing removal |
| `detect.py` | training, baselines, tests, real-data predictions |
| `compress.py` | rebuilding curves from fewer points |
| `results/` | the numbers quoted here |

## Limits

- Photothermal excitation bends the cantilever differently from a tip force, so tip position
  needs a calibration on a hard surface (arXiv 2506.16226). We have no such measurement and
  use the static sensitivity, so heights in nm may carry a scale and timing error.
- The tip-sample model is an effective one (adhesive contact with damping and a stretching
  neck). It covers the range of the real curves but is not a calibrated material model, so
  we do not report elastic moduli.
- On real data we can show that our readings repeat, not that they are correct.
- The 90% error intervals held the truth 90% and 92% of the time on matched simulations,
  84% and 91% with the wrong probe, and 92% and 87% with real instrument noise.
- We used 8 scan lines per direction from one file of each polymer blend.
