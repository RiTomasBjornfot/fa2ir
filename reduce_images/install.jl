using Pkg

# Install all dependencies needed by reduce_images.jl
Pkg.add([
    "GLMakie",
    "JLD2",
    "JSON",
    "Images",
    "Statistics",
    "Clustering",
    "ProgressMeter",
    "Pipe",
    "ImageFiltering",
])
