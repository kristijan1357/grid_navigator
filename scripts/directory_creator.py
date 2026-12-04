import os

def create_directories():
    # Define the main directory name
    main_directory = "output"

    # Create the main directory if it doesn't exist
    if not os.path.exists(main_directory):
        os.makedirs(main_directory)

    # Define the subdirectories
    subdirectories = ["grid", "grid_diagonal", 
                      "terrain_diagonal", "terrain",
                      "grid_nowaypoints", "grid_nowaypoints_diagonal"]

    # Create the subdirectories inside the main directory
    for subdir in subdirectories:
        subdir_path = os.path.join(main_directory, subdir)
        if not os.path.exists(subdir_path):
            os.makedirs(subdir_path)
            print(f"Created directory: {subdir_path}")