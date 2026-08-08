"""
Morphological operations and skeleton analysis module.

This module provides functions for:
1. Skeletonization of binary images using different algorithms
2. Graph extraction from skeleton images
3. Analysis of skeleton components including length measurements
4. Visualization of connected components
"""

import cv2
import networkx as nx
import numpy as np
import numpy.typing as npt
import skimage
from scipy.spatial import KDTree


def skeletonize_cv2(src: npt.NDArray[np.uint8], method: str = "zhang") -> npt.NDArray[np.uint8]:
    """
    Compute the skeleton of a binary image using OpenCV implementation.

    Parameters
    ----------
    src : npt.NDArray[np.uint8]
        Binary image to be skeletonized.
        Zeros represent background, nonzero values are foreground.
    method : str, optional
        Skeletonization algorithm to use:
        - 'zhang': Zhang-Suen algorithm (default)
        - 'lee': Guo-Hall algorithm

    Returns
    -------
    npt.NDArray[np.uint8]
        Skeletonized binary image.

    Raises
    ------
    ValueError
        If the specified method is not supported.
    """
    match method:
        case "zhang":
            return cv2.ximgproc.thinning(src, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        case "lee":
            return cv2.ximgproc.thinning(src, thinningType=cv2.ximgproc.THINNING_GUOHALL)
        case _:
            raise ValueError(f"Invalid method: {method}")


def skeletonize_skimage(src: npt.NDArray[np.uint8], method: str = "zhang") -> npt.NDArray[np.uint8]:
    """
    Compute the skeleton of a binary image using scikit-image implementation.

    Parameters
    ----------
    src : npt.NDArray[np.uint8]
        Binary image to be skeletonized.
        Zeros represent background, nonzero values are foreground.
    method : str, optional
        Skeletonization algorithm to use:
        - 'zhang': Zhang-Suen algorithm (default)
        - 'lee': Lee algorithm

    Returns
    -------
    npt.NDArray[np.uint8]
        Skeletonized binary image.
    """
    return skimage.morphology.skeletonize(src, method=method).astype(np.uint8) * 255


def extract_graph_from_skeleton(skeleton: npt.NDArray[np.uint8]) -> nx.Graph:
    """
    Transform skeleton image to graph representation.

    Creates a graph where each pixel in the skeleton becomes a node,
    and adjacent pixels are connected by edges.

    Parameters
    ----------
    skeleton : npt.NDArray[np.uint8]
        Skeletonized binary image.
        Zeros represent background, nonzero values are foreground.

    Returns
    -------
    nx.Graph
        Graph representation of the skeleton where:
        - Nodes are (y, x) coordinates of skeleton pixels
        - Edges connect adjacent pixels using Euclidean pixel distance
    """
    G = nx.Graph()
    points = np.column_stack(np.where(skeleton > 0))  # returns (y, x) coordinates

    for y, x in points:
        neighbors = [
            (y + dy, x + dx)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
            if (0 <= y + dy < skeleton.shape[0] and 0 <= x + dx < skeleton.shape[1] and skeleton[y + dy, x + dx] > 0)
        ]

        for neighbor_y, neighbor_x in neighbors:
            G.add_edge(
                (y, x),
                (neighbor_y, neighbor_x),
                weight=float(np.hypot(neighbor_y - y, neighbor_x - x)),
            )

    return G


def measure_component_lengths(G: nx.Graph) -> list[dict]:
    """
    Measure various length statistics for each connected component in the graph.

    Parameters
    ----------
    G : nx.Graph
        Graph representation of a skeleton.

    Returns
    -------
    list[dict]
        List of dictionaries containing statistics for each component:
        - total_length: Sum of all edge weights
        - longest_path_length: Length of the longest path
        - num_nodes: Number of nodes in the component
    """
    components = list(nx.connected_components(G))
    component_stats = []

    for component in components:
        subgraph = G.subgraph(component)
        total_length = sum(nx.get_edge_attributes(subgraph, "weight").values())

        # calculate the longest path (maximum distance between all nodes)
        longest_path_length = 0
        for node in subgraph.nodes():
            lengths = nx.single_source_dijkstra_path_length(subgraph, node)
            longest_path_length = max(longest_path_length, max(lengths.values(), default=0))

        component_stats.append(
            {
                "total_length": total_length,
                "longest_path_length": longest_path_length,
                "num_nodes": len(component),
            }
        )

    return component_stats


def measure_graph_length(G: nx.Graph) -> tuple[float, float]:
    """Calculate total and longest-path skeleton lengths.

    Parameters
    ----------
    G : nx.Graph
        Weighted skeleton graph.

    Returns
    -------
    tuple[float, float]
        Total edge length and longest shortest-path length in pixel units.
    """
    total_length = sum(nx.get_edge_attributes(G, "weight").values())

    # calculate the longest path (maximum distance between all nodes)
    longest_path_length = 0
    for node in G.nodes():
        lengths = nx.single_source_dijkstra_path_length(G, node)
        longest_path_length = max(longest_path_length, max(lengths.values(), default=0))

    return total_length, longest_path_length


def compute_nearest_edge_distances(G: nx.Graph) -> dict[str, float]:
    """
    Calculate distance statistics between endpoints and intersections in the graph.

    Parameters
    ----------
    G : nx.Graph
        Graph representation of a skeleton.

    Returns
    -------
    dict[str, float]
        Dictionary containing distance statistics:
        - mean: Average distance between points
        - std: Standard deviation of distances
        - max: Maximum distance
        - min: Minimum distance
    """
    edge_endpoints = set()

    # get the endpoints (degree 1) and intersections (degree 3 or more)
    for node in G.nodes():
        if G.degree(node) == 1 or G.degree(node) >= 3:
            edge_endpoints.add(node)

    edge_endpoints = np.array(list(edge_endpoints))

    if len(edge_endpoints) < 2:
        return {"mean": 0, "std": 0, "max": 0, "min": 0}

    # use KDTree to calculate the distance between the nearest edge
    tree = KDTree(edge_endpoints)
    distances, _ = tree.query(edge_endpoints, k=2)  # get the nearest 2 (1 is itself)
    nearest_distances = distances[:, 1]  # exclude itself

    return {
        "mean": np.mean(nearest_distances),
        "std": np.std(nearest_distances),
        "max": np.max(nearest_distances),
        "min": np.min(nearest_distances),
    }


def visualize_components(skeleton: npt.NDArray[np.uint8], G: nx.Graph) -> npt.NDArray[np.uint8]:
    """
    Visualize connected components by numbering them on the skeleton image.

    Parameters
    ----------
    skeleton : npt.NDArray[np.uint8]
        Skeletonized binary image.
    G : nx.Graph
        Graph representation of a skeleton.

    Returns
    -------
    npt.NDArray[np.uint8]
        BGR image with numbered components.
        Each component is labeled with its index at its centroid.
    """
    # convert to color image
    vis_img = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

    # calculate the center of each connected component and draw the number
    for i, component in enumerate(nx.connected_components(G), 1):
        # get the coordinates of the connected component
        coords = np.array(list(component))
        center_y = int(np.mean([c[0] for c in coords]))
        center_x = int(np.mean([c[1] for c in coords]))

        # draw the number
        cv2.putText(vis_img, str(i), (center_x, center_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return vis_img
