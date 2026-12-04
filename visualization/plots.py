import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os


def plot_grid(agent):
    """This method plots the environment of the agent.
    Works for grid environments.
    """
    # Create a copy of the environment map
    grid = np.zeros((agent.environment.state_space.shape[0],
                     agent.environment.state_space.shape[1]))

    # Set obstacles to 1
    for obstacle in agent.environment.obstacles:
        row = obstacle[0]
        col = obstacle[1]
        grid[row][col] = 1

    # Set waypoints to 2
    for waypoint in agent.environment.waypoints:
        row = waypoint[0]
        col = waypoint[1]
        grid[row][col] = 2

    # Define custom colors for the colormap
    if not agent.environment.waypoints:
        colors = ['white', 'black']

    if not agent.environment.obstacles:
        colors = ['white', 'lime']

    if agent.environment.obstacles and agent.environment.waypoints:
        colors = ['white', 'black', 'lime']

    cmap = mcolors.ListedColormap(colors)

    # Plot the data with the custom colormap
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Display 'S' for starting position
    ax.text(agent.environment.starting_position[1], 
            agent.environment.starting_position[0],
            'S', ha='center', va='center', color='black', fontsize=20)

    # Display 'F' for finish line
    ax.text(agent.environment.finish_line[1], 
            agent.environment.finish_line[0], 'F',
            ha='center', va='center', color='black', fontsize=20)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.title("Grid World")
    plt.show()


def plot_current_position_grid(agent):
    """This method plots the Environment and the current position of 
    the agent. Draws the letter R at the agent's position.
    Works for grid environments.
    """
    # Create a copy of the environment map
    grid = np.zeros((agent.environment.state_space.shape[0],
                     agent.environment.state_space.shape[1]))

    # Set obstacles to 1
    for obstacle in agent.environment.obstacles:
        row = obstacle[0]
        col = obstacle[1]
        grid[row][col] = 1

    # Set waypoints to 2
    for waypoint in agent.environment.waypoints:
        row = waypoint[0]
        col = waypoint[1]
        grid[row][col] = 2

    # Define custom colors for the colormap
    if not agent.environment.waypoints:
        colors = ['white', 'black']

    if not agent.environment.obstacles:
        colors = ['white', 'lime']

    if agent.environment.obstacles and agent.environment.waypoints:
        colors = ['white', 'black', 'lime']

    # Plot the data with the custom colormap
    cmap = mcolors.ListedColormap(colors)
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Display 'R' for current position
    ax.text(agent.environment.state[1], 
            agent.environment.state[0], 'R', ha='center',
            va='center', color='black', fontsize=20)

    # Display 'F' for finish line if the agent is not there
    if agent.environment.state != agent.environment.finish_line:
        ax.text(agent.environment.finish_line[1], 
                agent.environment.finish_line[0], 'F',
                ha='center', va='center', color='black', fontsize=20)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, agent.environment.state_space.shape[0], 1),
                  minor=True)
    ax.set_yticks(np.arange(-0.5, agent.environment.state_space.shape[1], 1),
                  minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

    ax.set_xticks([])
    ax.set_yticks([])

    plt.title("Grid World")
    plt.show()


def plot_image_current_position_grid(agent):
    """This method plots the Environment and the current position of 
    the agent. Plots an image of a robot instead of the letter R.
    Works for grid environments.
    """
    # Create a copy of the environment map
    grid = np.zeros((agent.environment.state_space.shape[0],
                     agent.environment.state_space.shape[1]))

    # Set obstacles to 1
    for obstacle in agent.environment.obstacles:
        row = obstacle[0]
        col = obstacle[1]
        grid[row][col] = 1

    # Set waypoints to 2
    for waypoint in agent.environment.waypoints:
        row = waypoint[0]
        col = waypoint[1]
        grid[row][col] = 2

    # Define custom colors for the colormap
    if not agent.environment.waypoints:
        colors = ['white', 'black']

    if not agent.environment.obstacles:
        colors = ['white', 'lime']

    if agent.environment.obstacles and agent.environment.waypoints:
        colors = ['white', 'black', 'lime']

    # Plot the data with the custom colormap
    cmap = mcolors.ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.matshow(grid, cmap=cmap)

    # Get the path to the image
    current_file_path = os.path.abspath(__file__)
    current_file_path = os.path.dirname(os.path.dirname(current_file_path))
    image_path = os.path.join(current_file_path, 'images', 'robotce.png')

    # Display robot image at current position
    robot_image = plt.imread(image_path)
    ax.imshow(robot_image, extent=(agent.environment.state[1] - 0.5,
                                   agent.environment.state[1] + 0.5,
                                   agent.environment.state[0] - 0.5,
                                   agent.environment.state[0] + 0.5),
                                   origin='lower')

    # Display 'F' for finish line if the agent is not there
    if agent.environment.state != agent.environment.finish_line:
        ax.text(agent.environment.finish_line[1], 
                agent.environment.finish_line[0], 'F',
                ha='center', va='center', color='black', fontsize=20)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, agent.environment.state_space.shape[0], 1),
                  minor=True)
    ax.set_yticks(np.arange(-0.5, agent.environment.state_space.shape[1], 1),
                  minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

    ax.set_xticks([])
    ax.set_yticks([])

    # Invert y axis to compensate
    ax.invert_yaxis()
    
    plt.title("Grid World", fontsize=20, pad=20)
    return fig,ax

def plot_value_function(agent, finish_line):
    """Plot the value function with respect to an end point.
    """
    # Reset the value function
    agent.reset_value_function()

    # Get optimal policy with respect to an end point
    agent.optimal_policy(finish_line)
    grid = agent.V.copy()

    # Remove obstacles from the grid to visualize only reachable states
    for obstacle in agent.environment.obstacles:
        row = obstacle[0]
        col = obstacle[1]
        grid[row][col] = np.nan

    # Create a new figure
    plt.figure()
    
    # Plot the grid representing the value function
    plt.imshow(grid, cmap='coolwarm_r', interpolation='nearest')
    plt.colorbar()
    plt.title("Agent's value function")
    return plt


def plot_path_grid(agent):
    """This method plots the environment, the current position
    and the current path of the agent. Works for grid environments.
    """
    # Create a copy of the environment map
    grid = np.zeros((agent.environment.state_space.shape[0],
                     agent.environment.state_space.shape[1]))
    
    # Reset the agent's state to its initial position
    agent.reset_state()

    # Set obstacles to 1
    for obstacle in agent.environment.obstacles:
        row = obstacle[0]
        col = obstacle[1]
        grid[row][col] = 1

    # Set waypoints to 2
    for waypoint in agent.environment.waypoints:
        row = waypoint[0]
        col = waypoint[1]
        grid[row][col] = 2

    # Define custom colors for the colormap
    if not agent.environment.waypoints:
        colors = ['white', 'black']

    if not agent.environment.obstacles:
        colors = ['white', 'lime']

    if agent.environment.obstacles and \
       agent.environment.waypoints:
        colors = ['white', 'black', 'lime']

    # Plot the data with the custom colormap
    cmap = mcolors.ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.matshow(grid, cmap=cmap)

    # Get the path to the image
    current_file_path = os.path.abspath(__file__)
    current_file_path = os.path.dirname(os.path.dirname(current_file_path))
    image_path = os.path.join(current_file_path, 'images', 'robotce.png')

    # Display robot image at current position
    robot_image = plt.imread(image_path)
    ax.imshow(robot_image, extent=(agent.environment.state[1] - 0.5,
                                   agent.environment.state[1] + 0.5,
                                   agent.environment.state[0] - 0.5,
                                   agent.environment.state[0] + 0.5),
                                   origin='lower')

    # Display 'F' for starting position
    if agent.environment.state != agent.environment.finish_line:
        ax.text(agent.environment.finish_line[1],
                agent.environment.finish_line[0], 'F',
                ha='center', va='center', color='black', fontsize=20)

    # Add grid lines separating each square
    ax.set_xticks(
        np.arange(-0.5, agent.environment.state_space.shape[0], 1),
                  minor=True)
    ax.set_yticks(
        np.arange(-0.5, agent.environment.state_space.shape[1], 1),
                  minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()

    # Draw the path for the agent
    for action in agent.path:
        square1_center = (agent.environment.state[0],
                          agent.environment.state[1])
        
        agent.environment.perform_action(action)

        square2_center = (agent.environment.state[0],
                          agent.environment.state[1])
        
        ax.plot([square1_center[1], square2_center[1]],
                [square1_center[0], square2_center[0]],
                color='blue', linewidth = 4)

    plt.title("Agent's Optimal Path", fontsize=20, pad=20)
    return fig,ax


def plot_terrain(robot):
    """This method plots the environment of the agent.
    Works for terrain environments.
    """
    # Create a copy of the environment map
    grid = robot.environment.map.copy()

    # Initialize a custom colormap for the grid
    colors = ['red', 'yellow', 'lime']
    cmap = mcolors.ListedColormap(colors)

    # Plot the data with the custom colormap
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Iterate through every square
    for index, value in np.ndenumerate(grid):
        index = list(index)
        # Add 1 for green, 2 for yellow, 3 for red
        if (index != robot.environment.starting_position and
            index != robot.environment.finish_line):
            ax.text(index[1], index[0],
                    abs(int(value)), ha='center', va='center',
                    color='black', fontsize=12)

    # Display 'S' for starting position
    ax.text(robot.environment.starting_position[1],
            robot.environment.starting_position[0],
            'S', ha='center', va='center', color='black', fontsize=12)

    # Display 'F' for finish line
    ax.text(robot.environment.finish_line[1],
            robot.environment.finish_line[0], 'F',
            ha='center', va='center', color='black', fontsize=12)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.title("Terrain World")
    plt.show()


def plot_current_position_terrain(robot):
    """Plotting the environment and the current position of the agent.
    Draws the letter R at the agent's position. 
    Works for terrain environments.
    """
    # Create a copy of the environment map
    grid = robot.environment.map.copy()

    # Initialize a custom colormap for the grid
    colors = ['red', 'yellow', 'lime']
    cmap = mcolors.ListedColormap(colors)

    # Plot the data with the custom colormap
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Iterate through every square
    for index, value in np.ndenumerate(grid):
        index = list(index)
        # Add 1 for green, 2 for yellow, 3 for red
        if (index != robot.environment.state and
            index != robot.environment.finish_line):
            ax.text(index[1], index[0],
                    abs(int(value)), ha='center', va='center',
                    color='black', fontsize=12)

    # Display 'R' for current position
    ax.text(robot.environment.state[1], robot.environment.state[0],
            'R', ha='center', va='center', color='black', fontsize=12)

    # Display 'F' for finish line if the robot is not there
    if robot.environment.state != robot.environment.finish_line:
        ax.text(robot.environment.finish_line[1],
                robot.environment.finish_line[0], 'F',
                ha='center', va='center', color='black', fontsize=12)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.title("Terrain World")
    plt.show()


def plot_image_current_position_terrain(robot):
    """This method plots the environment and the current position of 
    the agent. Plots an image of a robot instead of the letter R.
    Works for terrain environments.
    """
    # Create a copy of the environment map
    grid = robot.environment.map.copy()

    # Initialize a custom colormap for the grid
    colors = ['red', 'yellow', 'lime']
    cmap = mcolors.ListedColormap(colors)

    # Plot the data with the custom colormap
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Iterate through every square
    for index, value in np.ndenumerate(grid):
        index = list(index)
        # Add 1 for green, 2 for yellow, 3 for red
        if (index != robot.environment.state and
            index != robot.environment.finish_line):
            ax.text(index[1], index[0],
                    abs(int(value)), ha='center', va='center',
                    color='black', fontsize=12)

    # Get the path to the image
    current_file_path = os.path.abspath(__file__)
    current_file_path = os.path.dirname(os.path.dirname(current_file_path))
    image_path = os.path.join(current_file_path, 'images', 'robotce.png')

    # Display robot image at current position
    robot_image = plt.imread(image_path)
    ax.imshow(robot_image, extent=(robot.environment.state[1] - 0.5,
                                    robot.environment.state[1] + 0.5,
                                    robot.environment.state[0] - 0.5,
                                    robot.environment.state[0] + 0.5),
                                    origin='lower')

    # Display 'F' for finish line if the robot is not there
    if robot.environment.state != robot.environment.finish_line:
        ax.text(robot.environment.finish_line[1],
                robot.environment.finish_line[0], 'F',
                ha='center', va='center', color='black', fontsize=12)

    # Add grid lines separating each square
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])

    # Invert y axis to compensate
    ax.invert_yaxis()

    plt.title("Terrain World")
    return fig, ax


def plot_path_terrain(robot):
    """This method plots the Environment, the current position of 
    the agent, and the agent's path. Works for terrain environments.
    """
    # Create a copy of the environment map
    grid = robot.environment.map.copy()

    # Reset the robot's state to its initial position
    robot.reset_state()

    # Plot the data with the custom colormap
    colors = ['red', 'yellow', 'lime']
    cmap = mcolors.ListedColormap(colors)

    # Create a new figure and axis for plotting
    fig, ax = plt.subplots()
    ax.matshow(grid, cmap=cmap)

    # Get the path to the image
    current_file_path = os.path.abspath(__file__)
    current_file_path = os.path.dirname(os.path.dirname(current_file_path))
    image_path = os.path.join(current_file_path, 'images', 'robotce.png')

    # Display robot image at current position
    robot_image = plt.imread(image_path)
    ax.imshow(robot_image, extent=(robot.environment.state[1] - 0.5,
                                   robot.environment.state[1] + 0.5,
                                   robot.environment.state[0] - 0.5,
                                   robot.environment.state[0] + 0.5),
                                   origin='lower')

    # Display 'F' for finish line
    ax.text(robot.environment.finish_line[1],
            robot.environment.finish_line[0], 'F',
            ha='center', va='center', color='black', fontsize=12)

    # Add grid lines separating each square
    ax.set_xticks(
        np.arange(-0.5, robot.environment.state_space.shape[0], 1),
        minor=True)
    ax.set_yticks(
        np.arange(-0.5, robot.environment.state_space.shape[1], 1),
        minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

    ax.set_xticks([])
    ax.set_yticks([])

    # Invert y axis to compensate
    ax.invert_yaxis()

    # Draw the path for the agent
    for action in robot.path:
        square1_center = (robot.environment.state[0],
                          robot.environment.state[1])
        robot.environment.perform_action(action)
        square2_center = (robot.environment.state[0],
                          robot.environment.state[1])
        ax.plot([square1_center[1], square2_center[1]],
                [square1_center[0], square2_center[0]],
                color='blue', linewidth = 4)

    # Iterate through every square
    for index, value in np.ndenumerate(grid):
        index = list(index)
        # Add 1 for green, 2 for yellow, 3 for red
        if (index != robot.environment.state and
            index != robot.environment.finish_line):
            ax.text(index[1], index[0],
                    abs(int(value)), ha='center', va='center',
                    color='black', fontsize=12)

    plt.title("Grid World")
    return fig,ax
