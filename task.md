Implementation Steps

Map Creation: Obtain a floor plan of the first level (a fire evacuation plan works well as a base). Mark 10–15 specific locations—such as the main entrance, elevator lobbies, stairwells, corners, or classroom doorways. Record the coordinates and the connectivity (paths) between these points.
Data Collection: Take 5–10 photos at each marked location, varying the angles and distances. On a separate day, capture an additional 3–5 photos per location for testing purposes. Also, take photos on other floors to verify that the system correctly identifies locations as "unlocatable."
Localization: Use DINOv2 to convert images into feature vectors and store them in a FAISS index. When a new photo is submitted, retrieve the 5 most similar images and determine the location via a voting mechanism. No model training is required for this step.
Navigation: Use NetworkX to construct a graph connecting the locations, and calculate routes using the A* algorithm.
Web Interface: Build a web application using Streamlit that allows users to upload photos, view the top 3 candidate locations, select a destination, and visualize the calculated route.
Evaluation: Calculate Top-1 accuracy and Recall@5. Assess whether performance improves when integrating ORB or LightGlue.