import cv2
import numpy as np

# --- 1. Get Image Path from User ---
image_path = input("Enter the path to your image: ")

# --- 2. Load the Image ---
image = cv2.imread(image_path)

# --- 3. Check if Image Loaded ---
if image is None:
    print(f"Error: Could not load image from {image_path}")
    print("Please make sure the file exists and the path is correct.")
else:
    # --- 4. Preprocessing ---
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # We invert the image. Blob detector often works better
    # by finding dark circles on a light background.
    # This makes the bright/reflective bubbles dark.
    gray_inverted = cv2.bitwise_not(gray)

    # --- 5. Set up Blob Detector Parameters ---
    # This is where all the tuning happens
    params = cv2.SimpleBlobDetector_Params()

    # Change thresholds (not always needed)
    params.minThreshold = 10
    params.maxThreshold = 200

    # Filter by Area (size in pixels)
    # This is the most important filter.
    # Adjust minArea to filter out tiny noise specks.
    # Adjust maxArea to filter out large reflections.
    params.filterByArea = True
    params.minArea = 5
    params.maxArea = 500

    # Filter by Circularity (1 = perfect circle)
    params.filterByCircularity = True
    params.minCircularity = 0.3 # Allows for slightly non-circular bubbles

    # Filter by Convexity (1 = perfectly convex)
    params.filterByConvexity = True
    params.minConvexity = 0.5

    # Filter by Inertia (1 = circle, 0 = line)
    params.filterByInertia = True
    params.minInertiaRatio = 0.1 # Allows for some elongation

    # --- 6. Create Detector and Find Blobs ---
    # Create a detector with the parameters
    detector = cv2.SimpleBlobDetector_create(params)

    # Detect blobs (bubbles) in the inverted image
    keypoints = detector.detect(gray_inverted)

    # --- 7. Count and Draw ---
    bubble_count = len(keypoints)
    
    # Draw detected blobs as red circles
    # cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS draws circles
    # with the size of the detected blob.
    output_image = cv2.drawKeypoints(image, keypoints, np.array([]), (0, 0, 255), 
                                      cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # Put the count on the image
    text = f"Bubble Count: {bubble_count}"
    cv2.putText(output_image, text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # --- 8. Display Results ---
    print(f"Bubbles detected: {bubble_count}")
    
    # Show the final image with counts
    cv2.imshow("Output", output_image)
    
    # Show the inverted image (for debugging)
    cv2.imshow("Inverted Gray Image (for debugging)", gray_inverted)
    
    # Wait for a key press and then close all windows
    cv2.waitKey(0)
    cv2.destroyAllWindows()