# Makefile for deleting contents of a directory with four subdirectories

# Directory to clean
DIRECTORY := output

# List of subdirectories
SUBDIRECTORIES := grid grid_diagonal terrain terrain_diagonal grid_nowaypoints grid_nowaypoints_diagonal

# Default target
.DEFAULT_GOAL := clean

# Clean directory
clean:
	@echo "Cleaning $(DIRECTORY)"
	@for dir in $(SUBDIRECTORIES); do \
		rm -rf $(DIRECTORY)/$$dir/*; \
	done
	@echo "Cleanup complete"
