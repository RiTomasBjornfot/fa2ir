#=
using Images, ImageFiltering, LinearAlgebra, Statistics, JSON
using GLMakie
using ProgressMeter
"""
        load_images(

Läs in .jpg-bilder, konvertera till gråskala och skala om till kvadratiskt format.

Input:
  - dir::AbstractString : katalog med .jpg-filer
  - sz::Int             : målstorlek (sz×sz) i pixlar

Output:
  - X::Vector{Matrix{Float32}} : N bilder som Float32-matriser

Not:
  - Filtrerar endast .jpg (skiftlägesokänsligt) och sorterar filnamn.
  - Visar förloppsindikator via ProgressMeter.
"""
function load_images(sx::Dict)
    dir = sx["dir"]
    sz = sx["image_size"]
    fps = sort(filter(fp -> endswith(lowercase(fp), ".jpg"), readdir(dir, join=true)))
    X = Vector{Matrix{Float32}}(undef, length(fps))
    @showprogress for (i, fp) in enumerate(fps)
        img = load(fp)
        g   = Gray.(img)
        ds  = imresize(g, (sz, sz))
        X[i] = Float32.(ds)
    end
    return X
end

"""
    gradmag_sobel(img::AbstractMatrix{<:Real})

Beräkna gradientmagnitud med Sobel efter lätt Gaussisk utjämning.

Input:
  - img::AbstractMatrix{<:Real} : gråskalebild

Output:
  - G::AbstractMatrix{<:Real} : gradientmagnitud per pixel

Not:
  - Applicerar Gaussisk utjämning (σ=1.5, kärna 11×11) för att dämpa brus.
  - Använder separerbara Sobel-kärnor från ImageFiltering.
"""
function gradmag_sobel(img::AbstractMatrix{<:Real})
    # Gör bilden lite suddig 
    g = Kernel.gaussian((1.5, 1.5), (11, 11))
    img = imfilter(img, g)

    Kx, Ky = KernelFactors.sobel()   # två separerbara kärnor
    gx = imfilter(img, Kx)
    gy = imfilter(img, Ky)
    return sqrt.(gx .* gx .+ gy .* gy)
end

"""
    im2mat(Z)

Vektoriserar en bildsekvens till en matris och kolumncentrerar.

Input:
  - Z::Vector{<:AbstractMatrix{<:Real}} : N bilder (samma storlek)

Output:
  - A::Matrix{Float32} : N×p där p = antal pixlar, kolumncentrerad

Not:
  - Varje bild radas ut med vec.
  - Subtraherar kolumnmedelvärde över N.
"""
function im2mat(Z)
    N, p = length(Z), length(Z[1])
    A = Matrix{Float32}(undef, N, p)
    for i in 1:N
        A[i, :] = vec(Z[i])
    end
    A .-= mean(A, dims=1)  # kolumncentrering
end

"""
    svd_projection(A, sx)

Projicerar data till de första komponenterna från SVD.

Input:
  - A::AbstractMatrix{<:Real} : N×p datamatris
  - sx::AbstractDict          : konfig, läser `n_components`

Output:
  - Y::AbstractMatrix{<:Real} : N×r projektion i komponentrummet

Not:
  - r = sx["n_components"].
"""
function svd_projection(A, sx)
    F = svd(A)
    r = sx["r"]  # välj litet tal, justera 10–50
    V_r = F.V[:, 1:r]
    A * V_r           # Y ∈ ℝ^{N×r}
end

"""
    temporal_dbscan(Y, sx)

Temporal DBSCAN utan externa ML-paket.

Input:
  - Y::AbstractMatrix{<:Real}  (N×d) inbäddningar (en rad per snitt i z-ordning)
Parametrar:
  - eps::Real      : radie för eps-grannskap (i inbäddningsrummet)
  - minpts::Int    : minsta antal punkter i eps-grannskapet för att vara kärnpunkt
  - window::Int    : tidsfönsterstorlek (sök endast j inom [i-window, i+window])

Output:
  - labels::Vector{Int} : längd N, kluster-id {1,2,...} eller -1 för brus

Not:
  - Grannskapet inkluderar punkten själv (standard i DBSCAN).
"""
function temporal_dbscan(Y::AbstractMatrix{<:Real}, sx::Dict)
    window = sx["db"]["window"]
    eps = sx["db"]["eps"]
    minpts = sx["db"]["minpts"]
    N, d = size(Y)
    @assert N > 0 "Y must have at least one row"
    @assert window ≥ 0 "window must be ≥ 0"
    @assert eps > 0 "eps must be > 0"
    @assert minpts ≥ 1 "minpts must be ≥ 1"

    # Statuskoder
    #const UNVISITED = 0
    #const NOISE = -1
    UNVISITED = 0
    NOISE = -1

    labels = fill(UNVISITED, N)
    visited = falses(N)

    eps2 = float(eps)^2  # använd kvadrerat avstånd (snabbare, stabilt)
    cluster_id = 0

    # Inline-distans: ||Y[i,:] - Y[j,:]||^2
    @inline function dist2(i::Int, j::Int)
        s = 0.0
        @inbounds for k in 1:d
            δ = float(Y[i,k]) - float(Y[j,k])
            s += δ*δ
        end
        return s
    end

    # Hitta eps-grannar inom tidsfönster
    function neighbors(i::Int)
        lo = max(1, i - window)
        hi = min(N, i + window)
        neigh = Int[]
        sizehint!(neigh, hi - lo + 1)
        @inbounds for j in lo:hi
            if dist2(i, j) ≤ eps2
                push!(neigh, j)
            end
        end
        return neigh
    end

    # Expandera kluster från en kärnpunkt
    function expand_cluster!(i::Int, neigh::Vector{Int}, cid::Int)
        labels[i] = cid

        # Vi använder en kö (vektor + index) för att undvika popfirst! (dyrt)
        queue = copy(neigh)
        qpos = 1

        while qpos ≤ length(queue)
            j = queue[qpos]
            qpos += 1

            if !visited[j]
                visited[j] = true
                neigh_j = neighbors(j)
                if length(neigh_j) ≥ minpts
                    # Sammanfogning: lägg till nya element som inte redan finns i kön
                    # (enkel O(n)-kontroll; duger ofta p.g.a. begränsat fönster)
                    for u in neigh_j
                        # undvik duplicat
                        found = false
                        for v in queue
                            if v == u
                                found = true
                                break
                            end
                        end
                        if !found
                            push!(queue, u)
                        end
                    end
                end
            end

            # Om j är brus eller olabelad: lägg in i klustret
            if labels[j] == UNVISITED || labels[j] == NOISE
                labels[j] = cid
            end
        end
    end

    # Huvudloop
    for i in 1:N
        if visited[i]
            continue
        end
        visited[i] = true

        neigh = neighbors(i)
        if length(neigh) < minpts
            labels[i] = NOISE
        else
            cluster_id += 1
            expand_cluster!(i, neigh, cluster_id)
        end
    end

    # Alla kvarvarande UNVISITED (ska normalt ej finnas) sätts som brus
    for i in 1:N
        if labels[i] == UNVISITED
            labels[i] = NOISE
        end
    end

    return labels
end
=#
using JSON
include("tdbscan.jl") # läser in TDBSCAN

# ===========
#   HUVUDDEL
# ===========
sx = JSON.parsefile("svd_stscan.json")
println("\n⚙️ Inställningar: ")
[println("\t", x[1], " => ", x[2]) for x in sx]

# Steg 1: läs in och skala ner
println("\n📥 Läser in bilder från: ", sx["image_dir"])
X = TDBSCAN.load_images(sx)

# Steg 2: gradientmagnitud
println("\n🧭 Tar ut styrkan på gradienterna i bilderna...")
Z = TDBSCAN.gradmag_sobel.(X)

# Steg 3: vektorisera till A och kolumncentrera
println("\n🧮 Vektoriserar en bildsekvens till en matris och centrerar...")
A = TDBSCAN.im2mat(Z)

# Steg 4: SVD + projektion
println("\n🧱 Projicerar data till de \"r\" första egenvektorerna.")
Y = TDBSCAN.svd_projection(A, sx)

# Steg 5: Temporal DBSCAN
println("\n🫧 Temporal DBSCAN...")
labels = TDBSCAN.temporal_dbscan(Y, sx)

#
println("\nid\tcount")
for id ∈ sort(unique(labels))
    n =  findall(x -> x == id, labels) |> length
    println(id, "\t", n)    
end
scatterlines(labels)
