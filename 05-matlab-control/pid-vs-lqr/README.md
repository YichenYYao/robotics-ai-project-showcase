# PID vs LQR on a Spring–Mass–Damper

SciPy simulated a one-metre step and a −4 N disturbance from 7.0 to 7.3 s. PID vs LQR measured 23.81% vs 2.37% overshoot, 6.10 vs 1.92 s to settle, 0.1799 vs 0.1746 m peak disturbance error, and 0.1508 vs 0.1581 m RMS tracking error.

## Method

Both controllers include the 2 N equilibrium input. PID adds proportional, integral and velocity feedback. LQR uses a continuous Riccati solution and full state feedback. Settling uses the final pre-disturbance exit from the 2% band. Peak disturbance error is measured from 7 to just before 10 s; RMS uses all 16 seconds. The demo animates a cursor over the saved simulated response and compresses 16 simulated seconds into 16 seconds of video using sampled updates.

## Limitations

One plant and one tuning per controller. The chosen gains trade transient behavior against error integrated across the experiment. No physical hardware or MATLAB execution.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/response.csv)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-system-overview](media/screenshots/01-system-overview.png) · Position, force and tracking error over the simulated response.
- [02-step-response](media/screenshots/02-step-response.png) · The cursor shows the initial reference-tracking transient.
- [03-settling](media/screenshots/03-settling.png) · The cursor shows the pre-disturbance settling window.
- [04-disturbance](media/screenshots/04-disturbance.png) · The cursor shows the end of the applied force pulse.
- [05-recovery](media/screenshots/05-recovery.png) · The cursor shows position and force during recovery.
