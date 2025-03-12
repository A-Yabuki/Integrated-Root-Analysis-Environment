import cv2
import lib.img.cv2ext as cv2ext
import lib.img.morphology as morph

def main():
    img = cv2ext.imread("./demo/TestImage/R.png", cv2.IMREAD_GRAYSCALE)
    cv2ext.imshow(img, "img")
    skeleton = morph.skeletonize_skimage(img)
    graph = morph.extract_graph_from_skeleton(skeleton)
    lengths = morph.measure_component_lengths(graph)
    print(lengths)
    res = morph.visualize_components(skeleton, graph)
    cv2ext.imshow(res, "res")

if __name__ == "__main__":
    main()
