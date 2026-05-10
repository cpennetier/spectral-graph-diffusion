#import "@preview/cetz:0.4.2"
#import "@preview/cetz-plot:0.1.3"

#set page(width: auto, height: auto, margin: 0.5cm)
#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)

#cetz.canvas({
  import cetz.draw: *
  import cetz-plot.plot
  group(name: "p0", {
    set-origin((0.0, 0))
    plot.plot(size: (5.0, 5.0), x-label: [target gap (L1)], y-label: [pairwise Hamming], x-min: 0, x-max: 6.797, y-min: 0.143, y-max: 0.520, {
      plot.add(((2.4199, 0.4554), (1.6134, 0.4731), (0.8296, 0.4878), (1.1182, 0.4978), (2.2619, 0.4997)), mark: "o", style: (stroke: blue + 1pt))
    })
    content((1.9302255901581011, 4.296395923482395), text(size: 7pt)[$w=0$], anchor: "west")
    content((1.3369435815204833, 4.53211725010544), text(size: 7pt)[$w=1$], anchor: "west")
    content((0.7602969949071386, 4.726297647264562), text(size: 7pt)[$w=2$], anchor: "west")
    content((0.9726315678649249, 4.859407129549003), text(size: 7pt)[$w=3$], anchor: "west")
    content((1.8140005624840738, 4.884670549871203), text(size: 7pt)[$w=4$], anchor: "west")
    content((2.5, 5.6), text(size: 9pt, weight: "bold")[$lambda^* = 10$])
  })
  group(name: "p1", {
    set-origin((6.0, 0))
    plot.plot(size: (5.0, 5.0), x-label: [target gap (L1)], y-label: [pairwise Hamming], x-min: 0, x-max: 6.797, y-min: 0.143, y-max: 0.520, {
      plot.add(((1.3444, 0.4404), (1.3411, 0.4420), (0.9745, 0.4526), (0.9064, 0.4527), (0.8515, 0.4617)), mark: "o", style: (stroke: blue + 1pt))
    })
    content((1.1390269762037224, 4.097193097852033), text(size: 7pt)[$w=0$], anchor: "west")
    content((1.1365959129162169, 4.1192645530916066), text(size: 7pt)[$w=1$], anchor: "west")
    content((0.8669221843354529, 4.259635377744106), text(size: 7pt)[$w=2$], anchor: "west")
    content((0.8168189951265225, 4.261087646217717), text(size: 7pt)[$w=3$], anchor: "west")
    content((0.7763912734268646, 4.380022383087849), text(size: 7pt)[$w=4$], anchor: "west")
    content((2.5, 5.6), text(size: 9pt, weight: "bold")[$lambda^* = 12$])
  })
  group(name: "p2", {
    set-origin((12.0, 0))
    plot.plot(size: (5.0, 5.0), x-label: [target gap (L1)], y-label: [pairwise Hamming], x-min: 0, x-max: 6.797, y-min: 0.143, y-max: 0.520, {
      plot.add(((0.9154, 0.3769), (1.6358, 0.3164), (3.3026, 0.2613), (4.9267, 0.2121), (6.2966, 0.1628)), mark: "o", style: (stroke: blue + 1pt))
    })
    content((0.8233926714271753, 3.2557699231568433), text(size: 7pt)[$w=0$], anchor: "west")
    content((1.3534221574901055, 2.4524990514871523), text(size: 7pt)[$w=1$], anchor: "west")
    content((2.5795962313327894, 1.7211003414646244), text(size: 7pt)[$w=2$], anchor: "west")
    content((3.774328134478944, 1.068835135457316), text(size: 7pt)[$w=3$], anchor: "west")
    content((4.782171407949002, 0.41532945012879785), text(size: 7pt)[$w=4$], anchor: "west")
    content((2.5, 5.6), text(size: 9pt, weight: "bold")[$lambda^* = 16$])
  })
  content((8.5, 6.4), text(size: 10pt, weight: "bold")[Diversity-fidelity Pareto frontier (one panel per anchor target)])
})
