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
