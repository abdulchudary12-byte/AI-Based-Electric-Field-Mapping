# AI-Based Real-Time Electric Field Mapping

Applied Physics project, BSCS 1st Semester, Section A, University of South Asia (Fall 2026).
Made by **Abdul Rehman**.

The app shows the electric potential and field of line charges inside a grounded box.
A finite-difference Poisson solver gives the reference answer, and a neural network
trained on solver data predicts it.

## Features
- Animated field lines and a rotating 3D view of the potential
- Up to 16 draggable charges (groups of 4 added by superposition)
- AI prediction and physics solver side by side

## Run
    pip install -r requirements.txt
    python -m streamlit run app_game.py

To retrain the model and recreate the results:

    python efield_ai.py all

## Files
- `efield_ai.py`: solver, dataset, AI model, evaluation and optimiser
- `app_game.py`: web app
- `outputs/`: trained model, results and figures

## Limitations
The problem is 2-D on a 32 x 32 grid with normalized units. The 3D view shows the 2-D
potential as height. On this small grid the direct solver is faster than the AI.
