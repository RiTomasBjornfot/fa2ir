#!//home/tomas/.juliaup/bin/julia

using GLMakie
using JLD2, JSON
using Images
using Statistics
using Clustering
using ProgressMeter
import Pipe.@pipe as @p

"""
    import_images(sx)
Läser in bilder från mapp, skalar om och sparar till jld2
input:
sx : Dict med inställningar
    - name_prefix : prefix för filnamn (används i sparfil)
    - image_size : storlek att skala till, t.ex. [256, 256]
    - image_dir : mapp där bilderna ligger
    - save_dir : mapp där jld2-filen sparas

returnerar:
d : Dict med "images", "filenames" och "settings"
"""
function import_images(sx)
    prefix = sx["name_prefix"]
    sz = Tuple(sx["image_size"])
    dir = sx["image_dir"]
    sname = sx["save_dir"]*"images.jld2"

    # Läser in alla jpg filnamen i numerisk ordning 
    fnames = filter(f -> endswith(f, ".jpg"), readdir(dir, join=true, sort=true))
    # Läser in bilderna i gråskala
    print("\n  - Läser in bilderna från mappen ")
    printstyled(dir*"\n", italic=true, underline=true, color=:green)
    X = @showprogress map(fp -> imresize(Gray.(load(fp)), sz), fnames)
    # Sparar bilderna, filnamnen och inställningarna på matlab fil
    println("💾 Sparar bilderna i ", sname)
    d = Dict("images" => X, "filenames" => fnames, "settings" => sx) 
    save(sname, d)
    d
end

"""
    ssim_map(x, y; K1=0.01, K2=0.03, data_range=1.0, crop=true)

x, y: gråskalebilder (t.ex. Matrix{Float32} eller Gray)
K1,K2: SSIM-konstanter
data_range: dynamiskt omfång (t.ex. 1.0 om du normaliserat till [0,1])
crop: om true, ta bort kanter där fönstret inte är “fullt”

returnerar ssim_map
"""
function ssim_map(x, y; K1=0.01, K2=0.03, data_range=1.0, crop=true)
    xf = Float32.(x)
    yf = Float32.(y)

    k = Kernel.gaussian((1.5, 1.5), (11, 11))

    μx  = imfilter(xf, k)
    μy  = imfilter(yf, k)

    μx2 = μx .* μx
    μy2 = μy .* μy
    μxy = μx .* μy

    σx2 = imfilter(xf .* xf, k) .- μx2
    σy2 = imfilter(yf .* yf, k) .- μy2
    σxy = imfilter(xf .* yf, k) .- μxy

    C1 = (K1*data_range)^2
    C2 = (K2*data_range)^2

    num = (2f0*μxy .+ C1) .* (2f0*σxy .+ C2)
    den = (μx2 .+ μy2 .+ C1) .* (σx2 .+ σy2 .+ C2)

    x = num ./ den

    if crop
        r = fld(size(1.5, 1), 2)
        x = @view x[(1+r):(end-r), (1+r):(end-r)]
    end
    x
end
"""
    ssim_reduce(X, th, q)
Kollar vilka bilder som har högt Structural Similarity Index 
input:
X : vektor av gråskalebilder
th : tröskel för skillnad (1 - SSIM-kvantil)
q : kvantil för SSIM-mappar, t.ex. 0.01

returnerar:
score : ssim likheten 
r : index för ssim höga bilder i X
"""
function ssim_reduce(X, th, q)
    score, idx = [0.0], Int[]
    j = 1
    @showprogress for i ∈ 2:length(X)
        sm = ssim_map(X[j], X[i])
        
        # plockar ut skillnaden mellan bilderna
        # om s₀ == 0 är bilderna identiska 
        s₀ = 1 - quantile(vec(sm), q)
        if (s₀ > th)
            #println("map > th @: ", j ,", for ", i)
            push!(idx, j)
            j = i
        end
        push!(score, s₀)
    end
    score, idx
end

"""
    ssim_clusters(X, Y, q, ϵ, min_n)
Hittar kluster av pixlar där SSIM är låg mellan två bilder
input:
X, Y : gråskalebilder (t.ex. Matrix{Float32} eller Gray)
q : kvantil för att välja ut låg SSIM, t.ex. 0.01
ϵ : avståndsgräns för DBSCAN i pixelkoordinater
min_n : minsta antal grannar för DBSCAN-kluster

returnerar:
ci : kluster av pixlar (CartesianIndex) för låg SSIM
"""
function ssim_clusters(X, Y, q, ϵ, min_n)
    sm = ssim_map(X, Y)
    # All cartesian indices
    qq = quantile(vec(sm), q)
    i = @p findall(x -> x < qq, sm) 
    # convert "i" to points for clustering
    p = @p map(i -> [i[1] i[2]], i) |>  vcat(_...)' |> Float32.(_) 
    # clustering
    c = @p dbscan(p, ϵ, min_neighbors=min_n).clusters |> map(c -> c.core_indices, _)
    map(c₀ -> i[c₀], c)
end

"""
    ssim_cluster_centers(ci)
Räknar ut centren för varje kluster
input:
ci : kluster av pixlar (Vector{Vector{CartesianIndex}})

returnerar:
mn : centerpunkter för klustren
"""
function ssim_cluster_centers(ci)
    mn = Vector{Int64}[Int[]]
    for c ∈ ci
        p = @p map(c -> [c[1] c[2]], c) |> vcat(_...)
        mn0 = round.(Int, mean(p, dims=1)) |> vec
        push!(mn, mn0)
    end
    mn
end

"""
    q_image(ci)
Skapar en binär bild där klustren är markerade
input:
ci : kluster av pixlar (Vector{Vector{CartesianIndex}})

returnerar:
x : binär bild med markerade kluster
"""
function q_image(ci)
    x = zeros(Bool, (256, 256))
    for c ∈ ci
        x[c] .+= true
    end
    x
end

"""
    make_video(dX, ssim_i, ssim_c, sname)
Skapar en video med originalbilder och SSIM-kluster
input:
dX : reducerade bilder (urval från X)
ssim_i : index för valda bilder i X
ssim_c : kluster för varje bildpar (ssim_clusters per par)
sname : filnamn för videon (utan .mp4)

returnerar:
nothing
"""
function make_video(dX, ssim_i, ssim_c, sname)
    fig = Figure(size=(1000, 400))
    ax = map(i -> Makie.Axis(fig[1, i]), 1:3)
    hidedecorations!.(ax)
    record(fig, sname*".mp4", 1:(length(dX)-1); framerate=5) do i
        image!(ax[1], dX[i])
        ax[1].title="Image: "*string(ssim_i[i])
        q_img = q_image(ssim_c[i])
        image!(ax[2], q_img)
        image!(ax[3], dX[i+1])
        ax[3].title="Image: "*string(ssim_i[i+1])
    end
end

"""
    reduce(sx)
Kör hela pipeline: import, SSIM-reduktion, klustring och sparar resultat
input:
sx : Dict med inställningar från json
    - import : inställningar för import_images
    - ssim : inställningar för SSIM-analysen

returnerar:
nothing
"""
function reduce(sx)
    dir = sx["import"]["save_dir"]
    fname = dir*"images.jld2"

    println("\n📥 Importerar bilder...")
    println("\n\t 🛠️  Inställningar:")
    [println("\t\t",x[1], " =>  ", x[2]) for x in sx["import"]]
    if !isfile(fname)
        data = import_images(sx["import"])
    else
        print("\n  - Läser bilderna från ")
        printstyled(fname*"\n", italic=true, underline=true, color=:green)
        data = load(fname)
    end
    sx = sx["ssim"]
    println("\nSSIM Analys...")
    println("\n 🛠️  Inställningar:")
    [println("\t",x[1], " =>  ", x[2]) for x in sx]

    X = data["images"]
    th = sx["threshold"]
    q = sx["quantile"]
    ϵ = sx["epsilon"]
    min_neighbors  = sx["min_neighbors"]
                            #
    # Tar ut vilka bilder som skiljer sig åt
    println("\n🔍 Söker bilder med SSIM händelser...")
    score, ssim_i = ssim_reduce(X, th, q)
    n = length(ssim_i)
    println("📊 Hittade ", n, " bilder. (", round(100*n/length(X), digits=2), "%)")

    dX = X[ssim_i]
    println("\nHittar var i bilderna SSIM ligger...")
    ssim_c, ssim_cc = [], []
    @showprogress for i ∈ 1:(length(dX)-1)
        c = ssim_clusters(dX[i], dX[i+1], q, ϵ, min_neighbors)
        push!(ssim_c, c)
        cc = ssim_cluster_centers(c)
        push!(ssim_cc, cc)
    end
    sname = dir*"ssid_result"
    println("💾 Sparar resultatet i ", sname, ".json")
    d = Dict()
    d["filenames"] = data["filenames"][ssim_i]
    d["cluster_centers"] = ssim_cc
    d["image_index"] = ssim_i
    open(sname*".json", "w") do io
        JSON.print(io, d, 4)
    end
    #save(sname*".jld2", "images", dX, "data", d)

    println("🎥 Sparar en video i ", sname*".mp4")
    make_video(dX, ssim_i, ssim_c, sname)
    println("Klar...")
end

# ========
#   MAIN
# ========
sx = JSON.parsefile("ssim.json") |> reduce
