#import "@preview/cetz:0.4.2"

#set page(width: auto, height: auto, margin: 0.5cm)
#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)

#cetz.canvas({
  import cetz.draw: *

  // Two stacked panels: left = PatternBoost (search), right = diffusion (generation).
  let pw = 5.5
  let ph = 4.5
  let gap = 1.5

  // --- LEFT PANEL: PatternBoost search trajectory ----------------------------
  group(name: "search", {
    rect((0, 0), (pw, ph), stroke: rgb(80, 80, 80) + 0.5pt, fill: rgb(245, 245, 250))
    content((pw / 2, ph + 0.4), text(weight: "bold")[Search-side: PatternBoost])
    // Random init at lower-left.
    circle((0.6, 0.7), radius: 0.18, fill: rgb(180, 180, 180), stroke: none)
    content((0.6, 0.4), text(size: 7pt)[random init], anchor: "north")
    // Curve through intermediate points.
    let traj = ((0.6, 0.7), (1.4, 1.5), (2.0, 2.7), (3.0, 3.0), (3.6, 3.7))
    line(..traj, stroke: rgb(31, 119, 180) + 1pt, mark: (end: "stealth"))
    // Target region (upper right) — a satisfying-graph "well".
    rect((4.0, 3.0), (5.0, 4.0), fill: rgb(50, 180, 80, 30%), stroke: rgb(50, 180, 80) + 0.6pt)
    content((4.5, 3.5), text(size: 7pt)[satisfying region])
    content((pw / 2, -0.3), text(size: 7pt, fill: rgb(80, 80, 80))[graph space (schematic)])
  })

  // --- RIGHT PANEL: diffusion-CFG parallel arrows ----------------------------
  group(name: "diffusion", {
    set-origin((pw + gap, 0))
    rect((0, 0), (pw, ph), stroke: rgb(80, 80, 80) + 0.5pt, fill: rgb(250, 245, 245))
    content((pw / 2, ph + 0.4), text(weight: "bold")[Generation-side: diffusion + CFG])
    // Noise blob at upper-left.
    let noise = (0.7, 3.7)
    circle(noise, radius: 0.35, fill: rgb(160, 160, 160, 60%), stroke: none)
    content((noise.at(0), noise.at(1) - 0.6), text(size: 7pt)[Bernoulli noise], anchor: "north")
    // Three target wells: low-λ*, mid-λ*, high-λ*.
    rect((4.0, 0.2), (4.9, 1.0), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 0.6), text(size: 7pt)[low $lambda^*$])
    rect((4.0, 1.8), (4.9, 2.6), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 2.2), text(size: 7pt)[mid $lambda^*$])
    rect((4.0, 3.3), (4.9, 4.1), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 3.7), text(size: 7pt)[high $lambda^*$])
    // Three arrows from noise to the three wells.
    line(noise, (4.0, 0.6), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    line(noise, (4.0, 2.2), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    line(noise, (4.0, 3.7), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    content((pw / 2, -0.3), text(size: 7pt, fill: rgb(80, 80, 80))[graph space (schematic)])
  })

  content((pw + gap / 2, ph + 1.1),
    text(size: 10pt, weight: "bold")[Search vs. generation as duals])
})
