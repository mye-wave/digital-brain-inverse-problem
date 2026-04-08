# Digital Brain Inverse Problem with Neural Operators

This repository is a cleaned public snapshot of selected code from a digital brain inverse modeling project.

The core task is to infer neural stimulus from simulated BOLD signals under two settings:
- an ODE / graph-based setting on 246 brain regions
- a PDE / mesh-based setting on cortical surfaces

The project combines simulation pipelines and neural-operator-style models for the inverse problem.

## My Role

My main contribution in this project focused on the Fourier Neural Operator (FNO) part:
- implemented and iterated FNO-based baselines for inverse modeling
- explored ODE and PDE settings in a unified workflow
- examined spectral truncation issues when spectral methods are applied to biological signals
- prepared comparison baselines for model behavior and implementation variants

## Repository Contents

- `deeponet/`
  Selected DeepONet-style scripts for ODE and PDE inverse modeling.
- `fno/`
  FNO-related scripts, including data loading and baseline experiments.
- `simulation/`
  Simulation scripts for generating ODE/PDE samples and related helpers.
- `data_schema.json`
  Dataset schema describing the simulated BOLD-to-stimulus task.

## Problem Setup

Input:
- simulated BOLD signal
- graph or mesh structure

Target:
- neural stimulus over time

Two data tracks are used in the original project:
- ODE track: graph-based signals on 246 ROIs
- PDE track: mesh-based signals on cortical surfaces

## Notes on Public Release

This public version keeps lightweight code and configuration files only.

The following are intentionally omitted:
- raw or generated simulation data
- large intermediate files
- atlas resources and parameter libraries
- course-specific reports and bulky attachments

This keeps the repository focused on methods and implementation rather than storage of artifacts.

## Environment

A project environment file is included at:

- `simulation/environment.yml`

The original environment was built around Python 3.11, PyTorch, NumPy, pandas, h5py, numba, and related scientific computing packages.

## Running the Code

This repository is a code snapshot rather than a fully packaged reproduction pipeline.

Some scripts depend on local data assets that are not included in the public release. If you want to rerun the full workflow, you will need to provide:
- simulated ODE/PDE samples
- atlas or geometry files
- parameter libraries referenced by the simulation scripts

## File Structure

```text
digital-brain-inverse-problem/
  README.md
  .gitignore
  data_schema.json
  deeponet/
  fno/
  simulation/
```

## Summary

This repository reflects a project on neural-operator-based inverse modeling for digital brain simulation, with my work centered on FNO implementation, model refinement, and analysis of spectral truncation behavior in biologically inspired signals.
