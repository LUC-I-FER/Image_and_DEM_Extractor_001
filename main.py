import os
import time as t
import sys
import laspy
from PIL import Image
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from rasterio.transform import from_origin
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASET_DIR = "dataset"
TIME_DELAY = 0.4

def ensure_directories():
    """Create necessary directories if they don't exist"""
    os.makedirs(f"{DATASET_DIR}/tif", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/rgb_preview", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/rgb", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/rgb_filtered", exist_ok=True)
    os.makedirs(f"{DATASET_DIR}/rgb_filtered_preview", exist_ok=True)

def apply_gaussian_filter(rgb_array, sigma=1.0):
    # Apply Gaussian filter to each channel separately
    filtered_r = gaussian_filter(rgb_array[:, :, 0].astype(float), sigma=sigma)
    filtered_g = gaussian_filter(rgb_array[:, :, 1].astype(float), sigma=sigma)
    filtered_b = gaussian_filter(rgb_array[:, :, 2].astype(float), sigma=sigma)
    
    # Stack channels back together and convert to uint8
    filtered_rgb = np.stack([filtered_r, filtered_g, filtered_b], axis=-1)
    filtered_rgb = np.clip(filtered_rgb, 0, 255).astype(np.uint8)
    
    return filtered_rgb

def load_point_cloud_data(file_path, filename, res=1.0, filter_sigma=1.0):
    """Load and process point cloud data into raster images with Gaussian filtering"""
    try:
        laz = laspy.read(file_path)

        # Extract coordinates - note the scaling
        X = np.array(laz.x)
        Y = np.array(laz.y)
        Z = np.array(laz.z)
        
        print(f"Processing {len(X)} points...")
        print(f"X range: {X.min():.2f} to {X.max():.2f}")
        print(f"Y range: {Y.min():.2f} to {Y.max():.2f}")
        print(f"Z range: {Z.min():.2f} to {Z.max():.2f}")
        print(f"Gaussian filter sigma: {filter_sigma}")
        t.sleep(TIME_DELAY)
        # Handle color data - check if colors exist and scale properly
        if hasattr(laz, 'red') and np.any(laz.red > 0):
            print("Color data found, processing RGB...")
            # Scale colors from 16-bit to 8-bit
            R = (np.array(laz.red) / 256).astype(np.uint8)
            G = (np.array(laz.green) / 256).astype(np.uint8)
            B = (np.array(laz.blue) / 256).astype(np.uint8)
            has_colors = True
        else:
            print("No color data found, using grayscale based on elevation")
            # Create grayscale colors if no color data
            normalized_z = (Z - Z.min()) / (Z.max() - Z.min())
            intensity = (normalized_z * 255).astype(np.uint8)
            R = G = B = intensity
            has_colors = False

        # Create grid for interpolation
        xi = np.arange(X.min(), X.max(), res)
        yi = np.arange(Y.min(), Y.max(), res)
        xi, yi = np.meshgrid(xi, yi)
        t.sleep(TIME_DELAY)
        print(f"Grid size: {xi.shape}")

        # Interpolate elevation and colors
        zi = griddata((X, Y), Z, (xi, yi), method='linear', fill_value=0)
        
        # Interpolate colors
        if has_colors:
            ri = griddata((X, Y), R, (xi, yi), method='nearest', fill_value=0)
            gi = griddata((X, Y), G, (xi, yi), method='nearest', fill_value=0)
            bi = griddata((X, Y), B, (xi, yi), method='nearest', fill_value=0)
        else:
            # Create grayscale image for elevation
            zi_normalized = (zi - zi.min()) / (zi.max() - zi.min())
            ri = gi = bi = (zi_normalized * 255)

        # Ensure directories exist
        ensure_directories()

        # Save elevation as GeoTIFF
        transform = from_origin(X.min(), Y.max(), res, res)
        
        with rasterio.open(
            f"{DATASET_DIR}/tif/{filename}.tif",
            'w',
            driver='GTiff',
            height=zi.shape[0],
            width=zi.shape[1],
            count=1,
            dtype=zi.dtype,
            crs='EPSG:4326',
            transform=transform
        ) as dst:
            dst.write(zi, 1)

        # Create RGB array with proper data type
        rgb = np.stack((ri, gi, bi), axis=-1)
        
        # Convert to uint8 and handle any remaining float values
        if rgb.dtype != np.uint8:
            print(f"Converting RGB from {rgb.dtype} to uint8")
            # Clip values to 0-255 range and convert to uint8
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        
        print(f"Original RGB - shape: {rgb.shape}, dtype: {rgb.dtype}, range: [{rgb.min()}..{rgb.max()}]")

        # Save original RGB images
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.imshow(rgb)
        plt.title('Original RGB')
        plt.axis("off")
        
        # Apply Gaussian filter to RGB
        print("Applying Gaussian filter...")
        rgb_filtered = apply_gaussian_filter(rgb, sigma=filter_sigma)
        print(f"Filtered RGB - shape: {rgb_filtered.shape}, dtype: {rgb_filtered.dtype}, range: [{rgb_filtered.min()}..{rgb_filtered.max()}]")
        
        plt.subplot(1, 2, 2)
        plt.imshow(rgb_filtered)
        plt.title(f'Gaussian Filtered (σ={filter_sigma})')
        plt.axis("off")
        
        # plt.tight_layout()
        # plt.savefig(f"{DATASET_DIR}/rgb_preview/{filename}_comparison.png", 
        #            bbox_inches='tight', pad_inches=0, dpi=150)
        # plt.close()

        # Save individual images
        # Original RGB
        plt.figure(figsize=(6, 6))
        plt.imshow(rgb)
        plt.axis("off")
        plt.savefig(f"{DATASET_DIR}/rgb_preview/{filename}_preview.png", 
                   bbox_inches='tight', pad_inches=0, dpi=150)
        plt.close()

        Image.fromarray(rgb, 'RGB').save(f"{DATASET_DIR}/rgb/{filename}.png")

        # Filtered RGB
        plt.figure(figsize=(6, 6))
        plt.imshow(rgb_filtered)
        plt.axis("off")
        plt.savefig(f"{DATASET_DIR}/rgb_filtered_preview/{filename}_preview.png", 
                   bbox_inches='tight', pad_inches=0, dpi=150)
        plt.close()

        Image.fromarray(rgb_filtered, 'RGB').save(f"{DATASET_DIR}/rgb_filtered/{filename}.png")
        t.sleep(TIME_DELAY)
        print(f"Successfully processed {filename}")
        print(f" - Elevation TIFF: {DATASET_DIR}/tif/{filename}.tif")
        print(f" - Original RGB: {DATASET_DIR}/rgb/{filename}.png")
        print(f" - Filtered RGB: {DATASET_DIR}/rgb_filtered/{filename}.png")
        print(f" - Comparison preview: {DATASET_DIR}/rgb_preview/{filename}_comparison.png")
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        import traceback
        traceback.print_exc()

def normalize_channel(channel):
    """Normalize a single channel to 0-255 range"""
    cmin, cmax = channel.min(), channel.max()
    if cmax == cmin:
        return np.zeros_like(channel, dtype=np.uint8)
    return ((channel - cmin) / (cmax - cmin) * 255).astype(np.uint8)

def get_point_cloud_info(filepath):
    """Display information about the point cloud file"""
    try:
        las = laspy.read(filepath)

        # Basic header info
        print("=" * 50)
        print(f"File: {filepath}")
        print("=" * 50)
        print(f"Points: {len(las.points):,}")
        print(f"LAS version: {las.header.version}")
        print(f"Point format id: {las.header.point_format.id}")
        print(f"Point format: {las.header.point_format}")
        print(f"Available dimensions: {list(las.point_format.dimension_names)}")
        
        # Coordinate ranges
        print(f"X range: {las.x.min():.2f} to {las.x.max():.2f}")
        print(f"Y range: {las.y.min():.2f} to {las.y.max():.2f}")
        print(f"Z range: {las.z.min():.2f} to {las.z.max():.2f}")
        
        # Color info if available
        if hasattr(las, 'red'):
            print(f"Red range: {las.red.min()} to {las.red.max()}")
            print(f"Green range: {las.green.min()} to {las.green.max()}")
            print(f"Blue range: {las.blue.min()} to {las.blue.max()}")
            print("Color data: Available")
        else:
            print("Color data: Not available")
            
        # Show first few points as sample
        print("\nFirst 3 points sample:")
        for i in range(min(3, len(las.points))):
            sample_values = {
                "X": las.x[i],
                "Y": las.y[i],
                "Z": las.z[i]
            }
            if hasattr(las, 'red'):
                sample_values.update({
                    "R": las.red[i],
                    "G": las.green[i],
                    "B": las.blue[i]
                })
            print(f"Point {i+1}: {sample_values}")
            
    except Exception as e:
        print(f"Error reading {filepath}: {str(e)}")
        import traceback
        traceback.print_exc()

def augment_data(file_path, file_name):
    """Create augmented version with random colors"""
    try:
        las = laspy.read(file_path)
        
        # Create new LAS file with same header
        header = las.header
        out_las = laspy.LasData(header)
        
        # Copy all point data
        out_las.x = las.x
        out_las.y = las.y
        out_las.z = las.z
        
        # Add random colors
        out_las.red = np.random.randint(0, 65535, size=len(las.x), dtype=np.uint16)
        out_las.green = np.random.randint(0, 65535, size=len(las.x), dtype=np.uint16)
        out_las.blue = np.random.randint(0, 65535, size=len(las.x), dtype=np.uint16)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(file_name) if os.path.dirname(file_name) else ".", exist_ok=True)
        
        out_las.write(f"{DATASET_DIR}/laz/{file_name}.laz")
        print(f"Augmented data saved to: {file_name}")
        
    except Exception as e:
        print(f"Error augmenting data: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    os.system("clear")
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python script.py -p <file_path> <filename> [sigma]")
        print("  python script.py -i <file_path>")
        print("  python script.py -a <file_path> <output_filename>")
        print("\nExamples:")
        print("  python script.py -p input.laz output_name")
        print("  python script.py -p input.laz output_name 1.5")
        print("  python script.py -i input.laz")
        print("  python script.py -a input.laz augmented.laz")
        sys.exit(1)
    
    # Remove script name
    sys.argv.pop(0)
    command = sys.argv.pop(0)

    if command == "-p":
        if len(sys.argv) < 2:
            print("Error: -p requires file_path and filename")
            sys.exit(1)
        file_path = sys.argv.pop(0)
        filename = sys.argv.pop(0)
        
        # Check if sigma parameter is provided
        filter_sigma = 1.0  # default value
        if sys.argv:
            try:
                filter_sigma = float(sys.argv.pop(0))
                print(f"Using custom sigma: {filter_sigma}")
            except ValueError:
                print("Warning: Invalid sigma value, using default 1.0")
        
        load_point_cloud_data(file_path, filename, filter_sigma=filter_sigma)

    elif command == "-i":
        if len(sys.argv) < 1:
            print("Error: -i requires file_path")
            sys.exit(1)
        file_path = sys.argv.pop(0)
        get_point_cloud_info(file_path)

    elif command == "-a":
        if len(sys.argv) < 2:
            print("Error: -a requires file_path and output_filename")
            sys.exit(1)
        file_path = sys.argv.pop(0)
        file_name = sys.argv.pop(0)
        augment_data(file_path, file_name)

    else:
        print(f"Unknown command: {command}")
        print("Available commands: -p, -i, -a")