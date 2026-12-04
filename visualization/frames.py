import cv2
import os
import matplotlib.pyplot as plt
from visualization import plots


def save_images_grid(Robot, image_path):
    """Save images of Agent's path as PNG files for grid world.
    """
    i = 1
    # Iterate over actions in Agent's path
    for action in Robot.path:
        # Plot the next position
        fig, ax = plots.plot_image_current_position_grid(Robot)

        # Save the plot as an image
        image_save_path = image_path + f"frame_{i}.png"
        plt.savefig(image_save_path)

        # Close the plot to prevent it from displaying
        plt.close()

        # Peform the next action in the Agent's path
        i = i + 1
        Robot.environment.perform_action(action)

    # Plot the final position
    fig, ax = plots.plot_image_current_position_grid(Robot)

    # Save the plot as an image
    image_save_path = image_path + f"frame_{i}.png"
    plt.savefig(image_save_path)

    # Close the plot to prevent it from displaying
    plt.close()  


def save_images_terrain(Robot, image_path):
    """Save images of Agent's path as PNG files for terrain world.
    """
    i = 1

    # Iterate over actions in Agent's path
    for action in Robot.path:
        # Plot the next position
        fig, ax = plots.plot_image_current_position_terrain(Robot)

        # Save the plot as an image
        image_save_path = image_path + f"frame_{i}.png"
        plt.savefig(image_save_path)

        # Close the plot to prevent it from displaying
        plt.close()

        # Peform the next action in the Agent's path
        i += 1
        Robot.environment.perform_action(action)

    # Plot the final position
    fig, ax = plots.plot_image_current_position_terrain(Robot)

    # Save the plot as an image
    image_save_path = image_path + f"frame_{i}.png"
    plt.savefig(image_save_path)

    # Close the plot to prevent it from displaying
    plt.close()  


def create_video(image_folder, video_name):
    """This method creates videso from .png files.
    """
    # Get a list of image files in the specified folder
    images = [img for img in os.listdir(image_folder) if img.endswith(".png")]

    # Sort images based on frame number
    images.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))  

    # Read the first image to get dimensions
    frame = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, layers = frame.shape

    # Initialize a VideoWriter object to write the video
    video = cv2.VideoWriter(video_name, cv2.VideoWriter_fourcc(*'mp4v'),
                            1, (width,height))

    # Iterate over the sorted list of images and write them to the video
    for image in images:
        video.write(cv2.imread(os.path.join(image_folder, image)))

    # Release the video writer and close any remaining windows
    cv2.destroyAllWindows()
    video.release()


def save_images_value_function(Robot, image_path):
    """Save images of Agent's value function or functions.
    """
    i = 1

    # Iterate over waypoints in Agent's environment
    for waypoint in Robot.environment.waypoints:
        # Plot the value function for the waypoint
        plt = plots.plot_value_function(Robot, waypoint)

        # Save the plot as an image
        image_save_path = image_path + f"value_function_waypoint_{i}.jpg"
        plt.savefig(image_save_path)

        # Close the plot to prevent it from displaying
        plt.close()

        i = i + 1
    
    # Plot the value function for the finish line
    plt = plots.plot_value_function(Robot, Robot.environment.finish_line)
    
    # Construct image save path
    image_save_path = image_path + f"value_function_finish_line.jpg"
    plt.savefig(image_save_path)

    # Close the plot to prevent it from displaying
    plt.close()


def save_path_grid(Robot, image_path):
    """Save the plotted path of the agent as an image.
    Works for grid world environments.
    """
    # Plot the Agent's path
    fig, ax = plots.plot_path_grid(Robot)

    # Construct image save path
    image_save_path = image_path + f"frame_0.png"
    plt.savefig(image_save_path)

    # Close the plot to prevent it from displaying
    plt.close()


def save_path_terrain(Robot, image_path):
    """Save the plotted path of the agent as an image.
    Works for terrain world environments.
    """
    # Plot the Agent's path
    fig, ax = plots.plot_path_terrain(Robot)

    # Construct image save path
    image_save_path = image_path + f"frame_0.png"
    plt.savefig(image_save_path)

    # Close the plot to prevent it from displaying
    plt.close()

    