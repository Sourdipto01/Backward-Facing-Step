# Backward-Facing-Step
2D CFD simulation of incompressible laminar flow over a backward-facing step using Python, finite-difference methods and pressure correction. Includes pressure contours, velocity distribution, streamlines and reverse-flow visualisation.

BRIEF DESCRIPTION
## **Project Description**

Developed a 2D incompressible laminar flow simulation over a backward-facing step using Python, NumPy and Matplotlib. The Navier–Stokes equations are solved using a finite-difference approach with central-difference discretisation, explicit velocity prediction, a pressure Poisson equation solved through the Jacobi iterative method, and pressure-based velocity correction.

The physical domain consists of a 1 m backward-facing step, with a 1 m upstream channel and a 2 m downstream channel. A parabolic velocity profile is prescribed at the inlet, no-slip boundary conditions are applied to the channel walls and step surface, and a zero-gradient velocity condition is applied at the outlet. The simulation uses a uniform 181 × 61 computational grid at Reynolds number 100.

The resulting pressure and velocity fields are visualised through pressure contours, velocity magnitude contours, streamlines and downstream velocity profiles, with negative streamwise velocity cells identified to examine reverse-flow behaviour.

REFERENCES

- [12 Steps to Navier–Stokes by Prof. Lorena Barba](https://github.com/barbagroup/CFDPython)

- [uCFD – 4 Steps to Navier–Stokes by Prof. Tony Saad](https://github.com/saadtony/NumericalMethods)

- [Solving the Navier–Stokes Equations in Python](https://lorenabarba.com/blog/cfd-python-12-steps-to-navier-stokes/)

- [Experimental and Theoretical Investigation of Backward-Facing Step Flow – Armaly et al. (1983)](https://doi.org/10.1017/S0022112083002839)
