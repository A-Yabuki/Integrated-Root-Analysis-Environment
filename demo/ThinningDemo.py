"""
Test the thinning function.
"""

import cv2
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
import lib.img.morphology as morphology
import lib.img.cv2ext as cv2ext


def main():
    # Load image
    img = cv2.imread(r"./demo/TestImage/r.png", cv2.IMREAD_GRAYSCALE)
    img = cv2.inRange(img, 255, 255)

    cv2ext.imshow(img, "img")

    # Skeletonize
    skeleton = morphology.skeletonize_cv2(img)
    cv2ext.imshow(skeleton, "skeleton")

    # Extract graph from skeleton
    graph = morphology.extract_graph_from_skeleton(skeleton)

    # Get connected components and visualize
    components = list(nx.connected_components(graph))
    vis_img = morphology.visualize_components(skeleton, components)

    # Show result and visualize
    cv2ext.imshow(vis_img, "Labeled Components")

    # Measure component lengths
    component_stats = morphology.measure_component_lengths(graph)

    # Show result
    print(f"Connected component analysis results:\n")
    print(f"Total number of connected components: {len(component_stats)}\n")
    print("-" * 50)
    print("\n")

    for i, stats in enumerate(component_stats, 1):
        print(f"Connected component {i}:\n")
        print(f"  Number of nodes: {stats['num_nodes']}\n")
        print(f"  Total length: {stats['total_length']:.1f} pixels\n")
        print(f"  Longest path length: {stats['longest_path_length']:.1f} pixels\n")
        print("-" * 30)
        print("\n")

    # Compute nearest edge distances
    nearest_edge_stats = morphology.compute_nearest_edge_distances(graph)
    print(f"Nearest edge distance statistics:\n")
    print("-" * 30)
    print("\n")
    print(f"  Mean distance: {nearest_edge_stats['mean']:.1f} pixels\n")
    print(f"  Maximum distance: {nearest_edge_stats['max']:.1f} pixels\n")
    print(f"  Minimum distance: {nearest_edge_stats['min']:.1f} pixels\n")
    print(f"  Standard deviation: {nearest_edge_stats['std']:.1f} pixels\n")


if __name__ == "__main__":
    main()
