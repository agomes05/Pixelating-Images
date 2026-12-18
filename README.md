# Pixel Lab: Rubik's Cube Mosaics Under Limited Resolution and Color

**Team:** Aidan Moss and Arthur Gomes
**Course:** CSCI 0452 (Image Processing), Middlebury College, Fall 2026
**Repository:** https://github.com/agomes05/Pixelating-Images
**Main notebook:** [`main.ipynb`](main.ipynb) (experimental notebook: [`Testing.ipynb`](Testing.ipynb))

**Contents:** [Introduction](#1-introduction) · [Methods](#2-methods) · [Results](#3-results) · [Accessibility](#4-accessibility) · [Ethical implications](#5-ethical-implications) · [Schedule](#6-schedule) · [Issues](#7-issues) · [Future work](#8-future-work) · [References](#9-references)

---

## 1. Introduction

### Goal

Imagine rebuilding a photograph as a wall of Rubik's Cubes. Each cube face is a 3 × 3 grid of stickers, and each sticker can only be one of six colors: white, yellow, orange, red, green, or blue. A mosaic that is 50 cubes across is therefore only 150 × 150 pixels, with six possible colors per pixel. Pixel Lab studies how to make that tiny, heavily restricted image look as much like the original photograph as possible.

Our main question was:

> **Which combination of pixelation, dithering, and color matching algorithms produces the most visually accurate representation of an original image under limited resolution and color constraints?**

We broke this into four sub-questions, one for each stage of the pipeline:

1. **Pixelation.** Does preserving object boundaries with superpixels improve visual accuracy compared with traditional square pixelation? *(Aidan)*
2. **Color quantization.** How does the choice of color space (RGB vs. CIELAB) and palette affect accuracy? *(Aidan)*
3. **Dithering.** Which dithering algorithm best preserves colors and gradients with a limited palette? *(Arthur)*
4. **Reconstruction.** To what extent can the effects of dithering be reversed to recover the original image? *(Arthur)*

### Context in the course

This project applies several core image-processing ideas from the course: spatial resampling, color spaces and perceptual color difference, quantization, error-diffusion dithering, segmentation, low-pass and non-linear filtering, and quantitative image-quality evaluation. Our first version only pixelated an image and applied dithering. After talking with Prof. Vaccari in office hours, we added superpixels, dithering on a graph, and the question of whether dithering can be reversed, which became sub-questions 1 and 4.

### Motivation

A physical cube mosaic is a concrete, visible example of a problem that every low-resolution display or printer faces: with few pixels and few colors, which algorithmic choices lose the least information? Because the palette is tiny and fixed, the effect of each choice is easy to see and to measure. Throwing the idea in the air due to Arthur's brother's passion for rubix cubes, we initially began this project as a fun pixelation idea and eventually transitioned into a research-based project.

### Sources consulted

Error diffusion follows Floyd and Steinberg (1976) and the related Jarvis et al. (1976) and Atkinson kernels; ordered dithering uses a Bayer matrix (Bayer, 1973). Our region-merging superpixel method uses the same style of merge criterion as graph-based segmentation (Felzenszwalb & Huttenlocher, 2004). Image quality is measured with the structural similarity index (Wang et al., 2004). The implementation relies on NumPy (Harris et al., 2020), SciPy (Virtanen et al., 2020), scikit-image (van der Walt et al., 2014), NetworkX (Hagberg et al., 2008), Matplotlib (Hunter, 2007), Pillow, and ipywidgets. Our ethics discussion draws on Cromey (2010). Full citations are in [References](#9-references).

---

## 2. Methods

### 2.1 Data and constraint model

We use one standard test image, scikit-image's `data.astronaut()` (a 512 × 512 photograph of Eileen Collins, NASA, public domain), saved in this repository as `astronaut.png`.

| Parameter | Value |
|---|---|
| Cubes across | 50 (50 rows as well, since the image is square) |
| Stickers per cube face | 3 × 3 |
| Sticker grid | 150 × 150 |
| Palette | 6 colors (below) |

The image is reduced to the sticker grid with **BOX downsampling** (Pillow), which averages the source pixels that fall into each sticker. We call this the **pixelated reference**: it is the full-color 150 × 150 image, before any palette constraint.

| Color | RGB |
|---|---|
| white | (245, 245, 240) |
| yellow | (255, 213, 0) |
| orange | (255, 112, 0) |
| red | (197, 23, 48) |
| green | (0, 148, 89) |
| blue | (0, 70, 173) |

### 2.2 Color matching: RGB vs. CIELAB

`nearest_palette()` maps every pixel to its closest palette color. In RGB, "closest" is Euclidean distance between channel values. In CIELAB, we convert the image and the palette with scikit-image and take Euclidean distance there. CIELAB is designed so that equal numerical distances look like roughly equal differences to a human viewer, so matching in CIELAB tends to choose the color a person would choose.

### 2.3 Dithering

We implemented error diffusion ourselves in NumPy (`diffuse_dither()`). Each pixel, in row-major order, is snapped to its nearest palette color, and the rounding error is pushed onto pixels that have not been processed yet. The algorithms differ only in how the error is shared:

| Algorithm | Neighbors receiving error | Notes |
|---|---|---|
| Floyd–Steinberg | 4 pixels, weights 7, 3, 5, 1 (÷16) | Distributes all of the error |
| Atkinson | 6 pixels, weight 1 each (÷8) | Distributes only 6/8 of the error, so it keeps more contrast |
| Jarvis–Judice–Ninke | 12 pixels (÷48) | Wider spread, smoother but softer |
| Ordered (Bayer 4 × 4) | none | Adds a fixed threshold pattern before matching; regular texture |

Each algorithm can run in RGB or CIELAB space. In CIELAB the diffused error is a difference in Lab coordinates.

The key property of error diffusion is that it preserves the *average* color of a small area even though individual stickers are "wrong". That is the reason it should look right from a distance, and also the reason we expected it to be reversible by blurring.

### 2.4 Superpixels (sub-question 1)

Traditional pixelation cuts the image into a fixed square grid, so a square can straddle an object's edge and average two different colors into one. Superpixels instead group pixels into irregular regions that follow image boundaries.

Our `superpixel_image()` is written with a union-find structure:

1. Treat every pixel as its own region and compute the RGB distance between each pair of horizontally or vertically adjacent pixels.
2. Sort all of these edges from smallest to largest distance.
3. Walk the sorted edges. Merge the two regions if the edge distance is no larger than `min(variation_a + 220 / size_a, variation_b + 220 / size_b)`, where *variation* is the largest edge distance used to build a region so far. The `220 / size` term makes small regions easy to merge and large regions harder to grow.
4. Do a second pass that merges any region smaller than 19 pixels into a neighbor, so no tiny fragments survive.
5. Replace each region's pixels with the region's mean color.

On the 150 × 150 grid this produces **167 regions and 428 region borders**. This merge criterion is in the style of Felzenszwalb and Huttenlocher (2004); our code is our own implementation of the idea and is not copied from a library.

### 2.5 Dithering on a graph (suggested by Prof. Vaccari)

To dither *regions* instead of pixels, we build a NetworkX graph in which each superpixel is a node storing its mean CIELAB color, its area, and its centroid. Two nodes are connected if their regions touch, and the edge weight is the number of pixel pairs along the shared border (`graph_dither()`).

Dithering then works like Floyd–Steinberg, but on nodes:

1. Visit nodes in a fixed order (sorted by centroid, top to bottom, then left to right).
2. Snap the node's working color to its nearest palette color in CIELAB.
3. Divide the rounding error among *unvisited* neighbors in proportion to edge weight, multiplied by `min(area_node / area_neighbor, 1)`. This scaling keeps a small region's error from overwhelming a much larger neighbor.

We also tested two variants: **smoothed** (`graph_smooth()`, which first blends each node's color 50/50 with the weighted average of its neighbors), and a **Delaunay graph**, where neighbors come from a `scipy.spatial.Delaunay` triangulation of the region centroids instead of true shared borders.

### 2.6 Reconstruction (sub-question 4)

To test whether dithering can be undone, we start from the Floyd–Steinberg CIELAB six-color image and apply low-pass and non-linear filters from SciPy (`reconstruct()`): a Gaussian filter with σ ∈ {0.5, 1.0, 1.5, 2.0} applied to each color channel, and a 3 × 3 median filter. Then we compare the result with the pixelated reference. The Gaussian's σ is a tradeoff: too small leaves the dither dots, too large smears real edges.

### 2.7 Evaluation metrics

All metrics compare an output image with the **pixelated reference** (the full-color 150 × 150 grid).

* **Mean ΔE (CIELAB).** The straight-line distance in CIELAB between corresponding pixels, averaged over the image. Lower is better; about 1 is barely noticeable and around 50 is a clearly different color.
* **Blurred ΔE.** The same measure after applying a Gaussian blur (σ = 2) to each CIELAB channel of both images. This approximates viewing the image from a distance, which is how dithering is meant to be viewed.
* **SSIM** (Wang et al., 2004), from scikit-image. It compares local patterns of lightness, contrast, and structure; 0 is unrelated and 1 is identical. Higher is better.

### 2.8 What we used and what we wrote

| Library | Used for |
|---|---|
| NumPy | arrays, vectorized palette matching, our dithering code |
| Pillow | loading the image, BOX downsampling |
| scikit-image | RGB ↔ CIELAB conversion, SSIM, the astronaut test image |
| SciPy | `gaussian_filter`, `median_filter`, `Delaunay` |
| NetworkX | the superpixel graph |
| Matplotlib | figures |
| ipywidgets | the interactive comparison |

We did not use an existing dithering, segmentation, or graph-dithering project. The error-diffusion code, the superpixel merging, the graph dithering, the reconstruction experiments, and the evaluation are our own code built on the libraries above. Only the Floyd–Steinberg weights and the other kernels come from the published algorithms.

### 2.9 User interface

The project is run from a Jupyter notebook. Section 6 of `main.ipynb` is an interactive comparison built with ipywidgets:

* a **"Cubes across"** slider (10 to 80, in steps of 5),
* a **"Dither"** dropdown (Nearest, Floyd, Atkinson, Jarvis, Ordered),
* a **"Color space"** dropdown (rgb or lab).

Whenever a control changes, the notebook shows three panels side by side: the original, the pixelated image at that resolution, and the palette-constrained output.

For the physical build, the notebook exports **`cube_face_guide.csv`**, which has one row per cube (2,500 rows for the 50 × 50 mosaic). The columns `r1c1` through `r3c3` give the color name of each of the nine stickers on that cube face.

In addition to the Jupyter notebook, we created an interactive website that allows users to upload their own images and experiment with the different image processing techniques explored throughout our project. Users can adjust the resolution, switch between traditional pixelation and superpixelation, experiment with different dithering algorithms, and create their own custom color palettes. The website displays the original and processed images side by side, making it easy to visually compare how each adjustment affects the final result. We also included information buttons that explain how the different algorithms work. Our goal was to make the project more accessible and allow users to explore our research questions without needing any programming experience.

**Link**: https://pixel-lab-midd.deroy777.chatgpt.site

### 2.10 How to reproduce

1. Clone the repository: `git clone https://github.com/agomes05/Pixelating-Images.git`
2. Install the dependencies: `pip install numpy matplotlib pillow scikit-image scipy networkx ipywidgets jupyter`
3. Open `main.ipynb` and **Run All**. The notebook regenerates `astronaut.png`, every figure and table in the next section, and `cube_face_guide.csv`.

---

## 3. Results

All numbers below come from `main.ipynb` on the astronaut image (50 × 50 cubes, six colors).

### 3.1 Color space (sub-question 2)

![Three panels: the original astronaut photograph, the six-color version made by nearest RGB matching, and the six-color version made by nearest CIELAB matching. Both six-color versions show flat regions of white, blue, orange, and red.](images/fig1_nearest_color.png)

*Figure 1. Original, nearest-color in RGB, and nearest-color in CIELAB.*

Matching in CIELAB gave lower error than RGB (mean ΔE 37.87 vs. 40.46, SSIM 0.448 vs. 0.467 for nearest color; see Table 1). With only six palette colors, even the best match is far from the original, which shows that the palette is the main limit on accuracy.

### 3.2 Dithering (sub-question 3)

![A grid of eight panels comparing the pixelated reference with nearest-color, Floyd–Steinberg (RGB and CIELAB), Atkinson, Jarvis, and ordered dithering. The dithered versions show speckled patterns of the six colors that blend into smoother tones.](images/fig2_dithering_comparison.png)

*Figure 2. The pixelated reference and the palette-constrained versions produced by each method.*

**Table 1. Palette-constrained methods compared with the pixelated reference** (lower ΔE and higher SSIM are better).

| Method | Mean ΔE | Blurred ΔE | SSIM |
|---|---:|---:|---:|
| Pixelated, no palette (reference) | 0.00 | 0.00 | 1.000 |
| Nearest, RGB | 40.46 | 33.15 | 0.467 |
| Nearest, CIELAB | 37.87 | 31.48 | 0.448 |
| Floyd–Steinberg, RGB | 51.62 | 18.37 | 0.134 |
| Floyd–Steinberg, CIELAB | 52.22 | **13.16** | 0.109 |
| Atkinson, CIELAB | 44.29 | 16.07 | 0.258 |
| Jarvis, CIELAB | 51.51 | 13.55 | 0.120 |
| Ordered (Bayer), RGB | 43.13 | 29.81 | 0.309 |

The answer depends on how you measure. Up close (mean ΔE and SSIM), plain nearest-color matching scores best, and every error-diffusion method looks *worse* because it replaces flat areas with noisy dot patterns. From a distance (blurred ΔE), the ranking flips: Floyd–Steinberg in CIELAB is best at 13.16, compared with 31.48 for nearest color. Atkinson sits in between, trading some distance-viewing accuracy for better local structure (SSIM 0.258). Our first hypothesis, that dithering would simply improve accuracy, was wrong on the standard metrics, which is why we added the blurred measure.

### 3.3 Superpixels and graph dithering (sub-question 1)

![A single image of the astronaut rebuilt from 167 flat-colored superpixel regions that follow the contours of the helmet, face, and flag.](images/fig3_superpixel_average.png)

*Figure 3. The superpixel average: 167 regions, each filled with its mean color.*

![Four panels: superpixel average, region nearest color, graph dithered, and smoothed plus graph dithered. The last three use only the six palette colors on the same irregular regions.](images/fig4_graph_dithering.png)

*Figure 4. Superpixel average, region nearest color, graph dithering, and smoothed graph dithering.*

**Table 2. Superpixel and graph methods** (recorded from the `Testing.ipynb` scoring function).

| Method | Mean ΔE | Blurred ΔE | SSIM |
|---|---:|---:|---:|
| Superpixel average (no palette, reference) | **8.50** | **4.55** | **0.643** |
| Region nearest color (no dithering) | 39.52 | 34.41 | 0.375 |
| Graph dither, true borders | 43.20 | 32.59 | 0.326 |
| Graph dither, Delaunay | 42.16 | 32.86 | 0.331 |

![A horizontal bar chart of SSIM for the four methods in Table 2. The superpixel average has the longest bar, about 0.64, and the three palette-constrained methods are between about 0.33 and 0.38.](images/fig5_recorded_ssim.png)

*Figure 5. SSIM of the superpixel and graph methods.*

The superpixel average, which follows object boundaries and does not use the six-color palette, is by far the most accurate (SSIM 0.643), so preserving boundaries does help structure. Once the six-color palette is applied, region nearest color beats both graph-dithered versions on mean ΔE and SSIM. Switching from true-border neighbors to Delaunay neighbors changed **26.9%** of the sticker-grid pixels but did not improve any score, so the neighbor definition matters visually but not metrically.

### 3.4 Reconstruction (sub-question 4)

![Four panels: the pixelated source, the Floyd–Steinberg CIELAB dithered image, its Gaussian-smoothed reconstruction, and its median-filtered reconstruction. The Gaussian result looks closest to the source but softer.](images/fig6_reconstruction.png)

*Figure 6. Pixelated source, Floyd–Steinberg CIELAB dithering, and Gaussian and median reconstructions.*

**Table 3. Reversing Floyd–Steinberg CIELAB dithering with filters** (compared with the pixelated reference).

| Image | Mean ΔE | SSIM |
|---|---:|---:|
| Dithered (Floyd–Steinberg, CIELAB) | 52.22 | 0.109 |
| Median 3 × 3 | 32.71 | 0.264 |
| Gaussian σ = 0.5 | 34.73 | 0.177 |
| Gaussian σ = 1.0 | 22.43 | 0.336 |
| **Gaussian σ = 1.5 (best)** | **22.41** | **0.354** |
| Gaussian σ = 2.0 | 22.79 | 0.333 |
| Nearest color, for reference | 37.87 | 0.448 |

A Gaussian filter with σ = 1.5 cut the mean color error from 52.22 to 22.41 (a reduction of about 57%) and more than tripled SSIM. Dithering is therefore **partly reversible**: filtering recovers the average colors well, and the result is closer in color than plain nearest-color matching (22.41 vs. 37.87). It does not recover sharp detail, because SSIM (0.354) is still below nearest color (0.448), and the remaining error never reaches zero. The best σ is in the middle of the range, as predicted: smaller values leave dots, larger values blur real edges.

### 3.5 Where it fails

* **Floyd–Steinberg looks worst up close.** Its mean ΔE (52.22) and SSIM (0.109) are the worst of any method in Table 1, because dithering deliberately gives up per-pixel accuracy in exchange for accuracy of the local average. The failure is a mismatch between the metric and the design, not a bug.
* **Graph dithering did not beat simple region matching.** The error flowing between irregular regions of very different sizes is unstable, and the result depended on the visiting order and on the border weights. Our tests were not enough to find a setting that helped.
* **Filtering cannot restore what was never there.** No filter can bring back detail lost to the 150 × 150 grid or to the missing palette colors (there is no black or brown), so the reconstruction stays about 22 ΔE units away from the reference.

---

## 4. Accessibility

We looked at accessibility in three ways.

**Color identification.** The six cube colors are hard to tell apart for people with red–green color vision deficiency (red, orange, and green in particular), and the palette has no black or brown. Because a mosaic is built by placing colored stickers, a builder who cannot distinguish them needs another cue. We addressed this by exporting **color names**, not only a picture, in `cube_face_guide.csv`, so a builder can follow the guide by reading it, with or without a screen reader.

**Screen readers and custom palettes.** In the interface with custom palettes, a screen reader announces a swatch as something like "Custom color 2," which does not say which shade it is. Our proposed change is to give each swatch a visible name (for example Navy, Teal, Mint, Gold, Coral, Rose) and use that name as its screen-reader label.

**Keyboard access and images.** Users can already tab to a result and press Enter or Space to enlarge it. In this report, every figure has a text description (alt text) that explains what the image shows and the finding it supports, so the results do not depend on seeing the picture.

What we would still improve: use a color-blind-safe palette option, add a pattern or letter on each swatch, and add keyboard and screen-reader support to every notebook widget.

---

## 5. Ethical implications

Following the digital-image ethics guidelines in Cromey (2010), we tried to make sure that a convincing picture is also a faithful one. We identified three issues.

**Pixelation is not privacy.** People may assume that pixelating or dithering a face or text hides it. In our tests, simple filters recovered a large part of the dithered image (mean ΔE 52.22 down to 22.41). Stronger methods may do better, so nobody should treat pixelation or dithering as privacy protection. We make no claim that it is safe or unsafe, and we recommend against relying on it.

**Honest reporting.** Smoothing a dithered image gives a nicer picture, but the detail that was lost does not come back. To avoid implying a restoration, we report the leftover error for every method, keep the original image untouched, and list every parameter (grid size, palette, σ values, thresholds) so that the results can be checked.

**Who the palette serves.** A fixed six-color palette with no black or brown may represent dark skin tones poorly, and it is hard for red–green color-blind users. We exported color names for the build guide, but we tested only one image, so skin-tone fidelity is **untested** and we flag it as a limitation rather than claiming fairness.

---

## 6. Schedule

| Planned dates | Original goal (proposal) | Actual progress |
|---|---|---|
| Oct 31 – Nov 13 | Build the grid and map six colors. | **Nov 1:** mosaic comparison and assembly guide. |
| Nov 14 – 20 | Try superpixel segmentation. | **Nov 14:** working superpixel notebook. |
| Nov 21 – Dec 4 | Test photos and refine the tool. | **Dec 1:** website with custom palettes and superpixels. |
| Dec 9 and 18 | Present Dec 9; submit code and report Dec 18. | **Dec 8:** report draft and revised demo ready for rehearsal. |

We reached each milestone on or before its planned date, so the work was front-loaded. The reason is that our first version (grid, six colors, dithering) was finished very early, and we judged it too basic. That led to the meeting with Prof. Vaccari and to the added scope (superpixels, graph dithering, the reversal question), which used the time we had set aside for testing more photographs. As a result, we tested only one image in depth.

Our collaboration was informal and mostly asynchronous. We met briefly, and texted, to decide what to build next, but we rarely discussed how to implement it. Once we each took two of the four sub-questions, we worked independently and made our own implementation decisions, so our coordination was mainly checking in on what the other person had finished. This kept us ahead of our planned milestones and let us work in parallel, but it also meant our code and our design choices were not always aligned. For example, the superpixel comparison is not perfectly like-for-like with the grid pipeline (see [Issues](#7-issues)), and the report's numbers had to be reconciled between our notebooks and slides near the deadline. If we did this again, we would hold a short planning meeting before splitting the questions, to agree on a shared test image, metrics, and parameters, and we would schedule a mid-project check that our code ran end to end.

---

## 7. Issues

**The project felt too basic.** Our first version only pixelated an image and applied dithering. *What we did:* met with Prof. Vaccari and added superpixels, graph-based dithering, and the reversal question. *Effect:* it broadened the goal.

**Superpixels are irregular.** They do not line up with a fixed sticker grid. *What we did:* rendered superpixels as flat regions and compared two ways of finding neighbors (true borders vs. Delaunay, which changed 26.9% of blocks). *Effect:* question 1 is not a perfectly like-for-like comparison with the grid.

**Graph dithering is unstable.** Error flowing between regions of very different sizes behaved badly. *What we did:* capped how much error flows into larger regions and tested multiple visiting orders. *Effect:* results had to be reported cautiously.

**Unexpected results.** We expected dithering to improve accuracy, but on mean ΔE and SSIM it made things worse. *What we did:* added blurred ΔE to measure how it looks from a distance, where Floyd–Steinberg wins (13.16 vs. 31.48 for nearest color). *Effect:* our conclusion changed from "dithering wins" to "it depends on the metric."

---

## 8. Future work

* **More photographs.** Compare faces, sunsets, and buildings at the same grid and palette size. Everything here is based on a single image.
* **Palette choice.** Test whether six colors learned from each photograph preserve more detail than our six fixed sticker colors, and whether a larger or color-blind-safe palette helps.
* **Viewer preferences.** Hide the method names and ask viewers which version looks closest, then compare their choices with the measured scores, since no one metric matched our own impressions.
* **Better graph dithering.** Search for stable visiting orders and edge weights, and compare graph dithering with dithering the pixel grid inside each superpixel.
* **Stronger reversal.** Try methods more powerful than Gaussian and median filters to see how much of a dithered image can be recovered, which also bears on the privacy question above.

---

## 9. References

Algorithms and methods

Bayer, B. E. (1973). An optimum method for two-level rendition of continuous-tone pictures. *IEEE International Conference on Communications, Conference Record*, 26-11–26-15.

Felzenszwalb, P. F., & Huttenlocher, D. P. (2004). Efficient graph-based image segmentation. *International Journal of Computer Vision, 59*(2), 167–181.

Floyd, R. W., & Steinberg, L. (1976). An adaptive algorithm for spatial greyscale. *Proceedings of the Society for Information Display, 17*(2), 75–77.

Jarvis, J. F., Judice, C. N., & Ninke, W. H. (1976). A survey of techniques for the display of continuous tone pictures on bilevel displays. *Computer Graphics and Image Processing, 5*(1), 13–40.

Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612.

Software

Clark, J. A., & contributors. *Pillow (PIL fork)* [Computer software]. https://python-pillow.org

Hagberg, A., Schult, D., & Swart, P. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference*, 11–15.

Harris, C. R., et al. (2020). Array programming with NumPy. *Nature, 585*, 357–362.

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95.

Jupyter Widgets Community. *ipywidgets* [Computer software]. https://github.com/jupyter-widgets/ipywidgets

van der Walt, S., et al. (2014). scikit-image: Image processing in Python. *PeerJ, 2*, e453.

Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272.

Data

Astronaut test image (Eileen Collins, NASA, public domain), loaded through scikit-image's `data.astronaut()`.

Ethics

Cromey, D. W. (2010). Avoiding twisted pixels: Ethical guidelines for the appropriate use and manipulation of scientific digital images. *Science and Engineering Ethics, 16*(4), 639–667. https://pmc.ncbi.nlm.nih.gov/articles/PMC4114110/
