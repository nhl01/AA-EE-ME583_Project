# AA-EE-ME583_Project
Recreating "Nonlinear Backstepping Control of a Quadrotor-Slung Load System" for AA/ME/EE 583 AU26: Nonlinear Control Systems.
Nicholas L., Aditya J., Michael B., Mingyang (Peter) G., Tianxu L.

The Main Script would call the Analysis, Plotting, etc.

Analysis contains whatever analyses must be done, etc. Pretty self-explanatory.

params_config contains the model parameters and the reference trajectory. Call the reference anywhere it is needed using 

from params_config import reference, REF
r = reference(t, REF)
