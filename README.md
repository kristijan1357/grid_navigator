# Description

This project focuses on implementing path planning algorithms in Python to address challenges akin 
to those encountered in robotics navigation and manufacturing automation. The primary aim is to devise 
an efficient approach for determining the shortest path between two points within a 2D grid, accounting 
for obstacles, terrain, and waypoints.

# Requirements

- Python = 3.9.6

The `requirements.txt` file should list all Python libraries that the project
depends on, and they will be installed using:

If you do specify strict versions, it is important to do so for *all*
your dependencies, not just direct dependencies.
Strictly specifying only some dependencies is a recipe for environments
breaking over time.

# Execution & Output

- Install Dependencies: Ensure that the necessary dependencies are installed. You can install them using pip by running:
```
pip install -r requirements.txt
```
- Run the Script: Navigate to hiwi_assignment/ and Execute the main script of the project by running:
```
python main.py
```

Output Directory Structure:
Upon successful execution, the project will create the output directory with the following subdirectories:

1. grid
2. grid_diagonal
3. grid_nowaypoints
4. grid_nowaypoints_diagonal
5. terrain 
6. terrain_diagonal

Each subdirectory contains a video depicting the path of the agent as it navigates through the grid, as well as the frames the video is made of and value function for each finish line and waypoint.

After executing the main script of the project the makefile.mak file should be run with the command 
```
make -f makefile.mak clean
```
This will remove all pictures, videos from the subdirectories.
