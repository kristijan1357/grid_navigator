import numpy as np
import classes.world as World
from visualization import frames
import scripts.directory_creator as dc


def main():
    # Create output directory and subdirectories needed
    dc.create_directories()

    # Initialize grid worlds with and without diagonal moves allowed
    # With and without waypoints
    map = -np.ones((5,5))
    environments = [World.EasyGridWorld([5,5],[4,0],[[3,1],[1,2],[2,3],
                                        [3,4]],[0,4],[[2,2],[1,4]],True,map),
                    World.EasyGridWorld([5,5],[4,0],[[3,1],[1,2],[2,3],
                                        [3,4]],[0,4],[[2,2],[1,4]],False,map),
                    World.EasyGridWorld([5,5],[4,0],[[3,1],[1,2],[2,3],
                                        [3,4]],[0,4],[],True,map),
                    World.EasyGridWorld([5,5],[4,0],[[3,1],[1,2],[2,3],
                                        [3,4]],[0,4],[],False,map)]
    
    # Initialize paths to saved videos and frames
    paths = ['output/grid_diagonal/', 'output/grid/',
             'output/grid_nowaypoints_diagonal/', 'output/grid_nowaypoints/']

    # Iterate over the grid worlds to create videos
    for environment, path in zip(environments, paths):
        Robot = World.Agent(environment, 0.9, 0.01, 0.1)
        
        # Update agent's path to be optimal
        Robot.optimal_path()

        # Reset the state to starting position
        Robot.reset_state()

        # Save the agent's optimal path plot
        frames.save_path_grid(Robot, path)

        # Save the agent's value functions depending on waypoints
        frames.save_images_value_function(Robot, path)

        # Reset the state to starting position
        Robot.reset_state()

        # Save every frame of the agent's optimal path
        frames.save_images_grid(Robot, path)

        # Name of the output video file
        video_name = path + 'output_video.mp4'

        # Create the video
        frames.create_video(path, video_name)

    # Initialize terrain worlds with and without diagonal moves allowed
    map = np.zeros((5, 5))

    rewards_1 = [[0,0], [0,1], [1,0], [3,0], [4,0], [4,1], [0,4]]
    rewards_2 = [[0,2], [0,3], [1,1], [1,2], [1,4], [2,0], [2,1],
                 [2,4], [3,1], [4,2], [4,3], [4,4]]
    rewards_3 = [[1,3], [2,2], [2,3], [3,2], [3,3], [3,4]]

    for i in rewards_1:
        map[i[0]][i[1]] = -1

    for i in rewards_2:
        map[i[0]][i[1]] = -2

    for i in rewards_3:
        map[i[0]][i[1]] = -3

    environments = [World.EasyGridWorld([5,5],[4,0],[],[0,4],[],True,map),
                    World.EasyGridWorld([5,5],[4,0],[],[0,4],[],False,map)]
    
    # Initialize paths to saved videos and frames
    paths = ['output/terrain_diagonal/', 'output/terrain/']
    
    # Iterate over the terrain worlds to create videos
    for environment, path in zip(environments, paths):
        Robot = World.Agent(environment, 0.9, 0.01, 0.1)
        
        # Update agent's path to be optimal
        Robot.optimal_path()

        # Reset the state to starting position
        Robot.reset_state()

        # Save the agent's optimal path plot
        frames.save_path_terrain(Robot, path)

        # Save the agent's value functions depending on waypoints
        frames.save_images_value_function(Robot, path)

        # Reset the state to starting position
        Robot.reset_state()

        # Save every frame of the agent's optimal path
        frames.save_images_terrain(Robot, path)

        # Name of the output video file
        video_name = path + 'output_video.mp4'

        # Create the video
        frames.create_video(path, video_name)


if __name__ == "__main__":
    main()