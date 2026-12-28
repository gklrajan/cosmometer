import numpy as np
import cv2
import matplotlib.pyplot as plt
import glob
import os
import tifffile as tiff
import csv
from tqdm import tqdm


def load_images(image_folder):
    """Loads a sequence of images from a folder, supporting multiple formats."""
    image_files = sorted(glob.glob(os.path.join(image_folder, "*.*")))  # Match all file types
    images = []

    for f in image_files:
        try:
            if f.lower().endswith(".tif") or f.lower().endswith(".tiff"):
                img = tiff.imread(f)
            else:
                img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img)
        except Exception as e:
            print(f"Warning: Could not load {f} ({e})")

    return np.array(images), image_files


def compute_mean_image(images):
    """Computes the mean image across the entire stack."""
    mean_image = np.mean(images, axis=0)
    return mean_image


def detect_particle_events(images, threshold_matrix, hot_pixel_thresh=0.01, duration_thresh=1, streak_connectivity=3):
    """Detects cosmic events, hot pixels, and streaks based on a pixel-wise adaptive threshold."""
    num_frames, height, width = images.shape
    event_map = np.zeros((height, width), dtype=np.uint32)
    hot_pixel_map = np.zeros((height, width), dtype=np.uint32)
    streak_map = np.zeros((num_frames, height, width), dtype=np.uint32)  # Stores streaks across time

    event_list = []
    activation_count = np.zeros((height, width), dtype=np.uint32)
    active_duration = np.zeros((height, width), dtype=np.uint32)
    max_active_duration = np.zeros((height, width), dtype=np.uint32)

    # Analyze frame differences
    for i in tqdm(range(num_frames), desc="Processing frames"):
        events = images[i] > threshold_matrix
        event_map += events.astype(np.uint32)
        activation_count += events  # Count how often each pixel is active

        # Track consecutive activations across the entire stack
        active_duration[events] += 1
        active_duration[~events] = 0  # Reset if pixel turns off
        np.maximum(max_active_duration, active_duration, out=max_active_duration)

        # Store detected events
        for y, x in zip(*np.where(events)):
            event_list.append((i, x, y))

        # Streak detection: Require at least `streak_connectivity` connected pixels
        for y, x in zip(*np.where(events)):
            if np.sum(events[max(0, y-1):y+2, max(0, x-1):x+2]) >= streak_connectivity:
                streak_map[i, y, x] = 1

    # Hot pixel filtering: Remove pixels active in >hot_pixel_thresh fraction of total frames
    hot_pixels = activation_count > (hot_pixel_thresh * num_frames)
    # Remove pixels that were ON for more than `duration_thresh` consecutive frames at any point
    long_active_pixels = max_active_duration > duration_thresh
    excluded_pixels = hot_pixels | long_active_pixels

    event_map[excluded_pixels] = 0
    streak_map[:, excluded_pixels] = 0
    event_list = [(i, x, y) for (i, x, y) in event_list if not excluded_pixels[y, x]]

    return event_map, hot_pixels, streak_map, event_list


def compute_particle_flux(event_map, pixel_size_um, sensor_width_px, sensor_height_px, exposure_time_ms, num_frames, binning_factor=1):
    """Computes cosmic particle flux per pixel per day and per mm² per day (if dimensions provided)."""
    if binning_factor <= 0:
        raise ValueError("binning_factor must be positive")

    total_particle_events = np.sum(event_map)
    exposure_time_days = (exposure_time_ms * num_frames) / 86400000  # Convert ms to days

    if exposure_time_days <= 0:
        return 0.0, (0.0 if (pixel_size_um and sensor_width_px and sensor_height_px) else None)

    height_px, width_px = event_map.shape[:2]
    eff_width_px = (sensor_width_px // binning_factor) if sensor_width_px else width_px
    eff_height_px = (sensor_height_px // binning_factor) if sensor_height_px else height_px

    # Particle flux per pixel per day
    particle_flux_per_pixel = total_particle_events / (eff_width_px * eff_height_px * exposure_time_days)

    # Compute real-world particle flux (if dimensions are provided)
    if pixel_size_um and sensor_width_px and sensor_height_px:
        eff_pixel_size_um = pixel_size_um * binning_factor  # Effective pixel size increases
        sensor_area_mm2 = (eff_pixel_size_um * eff_width_px * eff_pixel_size_um * eff_height_px) / 1e6  # Convert um² to mm²
        particle_flux_real_world = total_particle_events / (sensor_area_mm2 * exposure_time_days)  # Events per mm² per day
    else:
        particle_flux_real_world = None  # Not computed if dimensions are unknown

    return particle_flux_per_pixel, particle_flux_real_world


def save_events_to_csv(event_list, output_csv):
    """Saves detected cosmic particle events to a CSV file."""
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "X Coordinate", "Y Coordinate"])
        writer.writerows(event_list)
    print(f"Particle event data saved to {output_csv}")
    

def compute_threshold_matrix(images, sample_fraction=0.05):
    """Computes the mean and standard deviation using a small fraction of frames to save memory."""
    num_frames = images.shape[0]
    if num_frames == 0:
        raise ValueError("Cannot compute threshold matrix from an empty image stack")
    sample_size = min(num_frames, max(100, int(num_frames * sample_fraction)))  # Up to all frames

    sampled_indices = np.random.choice(num_frames, sample_size, replace=False)  # Randomly pick frames
    sampled_images = images[sampled_indices]  # Subset of frames
    
    mean_image = np.mean(sampled_images, axis=0)
    std_image = np.std(sampled_images, axis=0)
    
    threshold_matrix = mean_image + 100 * std_image  # Adaptive threshold - a multiplier of 100 is likely an overkill but keeps false positives in check
    return threshold_matrix


def plot_results(event_map, hot_pixels, streak_map, event_list):
    """Plots detected cosmic particle events, hot pixels, streaks, and event locations."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))

    ax[0].imshow(event_map, cmap='hot', interpolation='none')
    ax[0].set_title("Cosmic Particle Events")

    ax[1].imshow(hot_pixels, cmap='gray', interpolation='none')
    ax[1].set_title("Detected Hot Pixels")

    plt.show()

    # Streak visualization: y on color bar, time on x-axis
    if np.any(streak_map):
        streak_t, streak_y, streak_x = np.where(streak_map)
        plt.figure(figsize=(10, 5))
        plt.scatter(streak_t, streak_x, c=streak_y, cmap='plasma', marker='o', alpha=0.5)
        plt.xlabel("Frame Number")
        plt.ylabel("X Coordinate")
        plt.colorbar(label="Y Coordinate")
        plt.title("Detected Cosmic Streaks Across Time")
        plt.show()

    # Scatter plot for cosmic event locations
    if event_list:
        event_frame, event_x, event_y = zip(*event_list)
        plt.figure(figsize=(10, 5))
        plt.scatter(event_x, event_y, c=event_frame, cmap='viridis', marker='o', alpha=0.5)
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.colorbar(label="Frame Number")
        plt.title("Detected Cosmic Particle Events")
        plt.show()


def main(image_folder, output_csv, pixel_size_um=None, sensor_width_px=None, sensor_height_px=None, exposure_time_ms=1, binning_factor=1):
    """Cosmometer: Detecting cosmic rays, muons, and high-energy particle interactions in digital camera sensors."""
    images, image_files = load_images(image_folder)
    print(f"Loaded {len(images)} images from {image_folder}")
    
    threshold_matrix = compute_threshold_matrix(images, sample_fraction=0.05)
    event_map, hot_pixels, streak_map, event_list = detect_particle_events(images, threshold_matrix)
    
    total_particle_events = np.sum(event_map)
    total_streaks = np.sum(streak_map)

    particle_flux_per_pixel, particle_flux_real_world = compute_particle_flux(
        event_map, pixel_size_um, sensor_width_px, sensor_height_px, exposure_time_ms, len(images), binning_factor
    )

    print(f"Total detected cosmic particle events: {total_particle_events}")
    print(f"Total detected streaks: {total_streaks}")
    print(f"Particle flux per pixel per day: {particle_flux_per_pixel:.6f}")

    if particle_flux_real_world is not None:
        print(f"Particle flux per mm² per day: {particle_flux_real_world:.6f}")
    else:
        print("Real-world cosmic flux not computed (sensor dimensions not provided)")

    save_events_to_csv(event_list, output_csv)
    plot_results(event_map, hot_pixels, streak_map, event_list)


# Run the script
if __name__ == "__main__":
    main(
        image_folder="D:/Gokul/2024-Widefield/dark_img_allCovered_",
        output_csv="cosmometer_events.csv",
        pixel_size_um=6.5,#um
        sensor_width_px=2048,#px
        sensor_height_px=1024,
        exposure_time_ms=30, #ms
        binning_factor=1
    )
