Nedan ges en matematisk beskrivning och pseudokod för flödet:

**downsample → gradient magnitude → SVD (PCA) → temporal DBSCAN**, där varje bild behandlas som en reell matris.

Jag skriver detta så att du direkt kan översätta till Julia (Images.jl/ImageFiltering.jl + LinearAlgebra) eller Python.

---

## 1. Notation och mål

Du har en ordnad sekvens av gråskalebilder (CT-slices) i stigande z:

[
I_z \in \mathbb{R}^{H\times W}, \quad z=1,\dots,N.
]

Målet är att gruppera bilder i kluster av “lika” slices (under en vald metrisk representation), men med en **temporal restriktion** så att ett kluster inte kopplar ihop slices som ligger långt ifrån varandra i z om du inte vill.

---

## 2. Steg 1: Downsample (dimensionreduktion i bildplanet)

Välj en nedskalningsoperator (D) som mappar (\mathbb{R}^{H\times W} \to \mathbb{R}^{h\times w}) med (h\ll H,; w\ll W).

[
\tilde I_z = D(I_z) \in \mathbb{R}^{h\times w}.
]

Praktiskt är (D) ofta bilinjär/bikubisk interpolation eller area-averaging. Syftet är:

* minska beräkningskostnad,
* dämpa högfrekvent brus,
* göra efterföljande feature-extraktion stabilare.

---

## 3. Steg 2: Gradient magnitude (lokal struktur, mindre känslig för global drift)

Definiera diskreta derivator (t.ex. Sobel):

[
G_x = K_x * \tilde I_z,\qquad G_y = K_y * \tilde I_z
]

där (K_x, K_y) är derivatfilter och (*) är konvolution.

Gradientmagnitud:

[
M_z = \sqrt{G_x^2 + G_y^2} \in \mathbb{R}^{h\times w}.
]

Motivering i din CT-kontekst:

* lokala strukturer (kanter/övergångar) blir framträdande,
* långsam intensitetsskiftning påverkar mindre än i råpixelrummet,
* små objekt som “växer fram” tenderar att ge ökande lokala gradienter.

Valfritt: lätt Gauss-blur före gradient för att minska brus.

---

## 4. Steg 3: Vektorisering och datamatris

Vektorisera (M_z) genom att stapla pixlarna (kolumnvis eller radvis):

[
x_z = \mathrm{vec}(M_z) \in \mathbb{R}^{p}, \quad p = h\cdot w.
]

Bygg datamatrisen:

[
A =
\begin{bmatrix}
x_1^\top \
x_2^\top \
\vdots \
x_N^\top
\end{bmatrix}
\in \mathbb{R}^{N\times p}.
]

Centrera kolumnvis (PCA-standard):

[
\mu = \frac{1}{N}\sum_{z=1}^N x_z,\qquad
A_c = A - \mathbf{1}\mu^\top.
]

---

## 5. Steg 4: SVD och lågdimensionell embedding (PCA via SVD)

SVD:

[
A_c = U\Sigma V^\top,
]

där

* (U\in\mathbb{R}^{N\times N}),
* (\Sigma\in\mathbb{R}^{N\times p}) (diagonal i praktiken),
* (V\in\mathbb{R}^{p\times p}).

Välj (r) komponenter ((r\ll \min(N,p))):

[
V_r \in \mathbb{R}^{p\times r} \quad \text{(de första r högra singularvektorerna)}.
]

Projektion (embedding) för varje slice:

[
y_z = (x_z - \mu)^\top V_r \in \mathbb{R}^{r}.
]

Samla embeddings:

[
Y =
\begin{bmatrix}
y_1^\top\
\vdots\
y_N^\top
\end{bmatrix}
\in \mathbb{R}^{N\times r}.
]

**Intuition:** (y_z) beskriver slice (z) i ett r-dimensionellt rum som fångar dominant variation i gradient-features. Detta är ofta mycket mer relevant än PCA på råpixlar.

---

## 6. Steg 5: Temporal DBSCAN (densitetsklustring med z-fönster)

Standard-DBSCAN definierar ett (\varepsilon)-grannskap med en metrisk distans (d(\cdot,\cdot)), ofta euklidisk.

### 6.1 Temporal begränsning

Inför ett z-fönster (w_z) (heltal), och säg att en punkt (y_j) kan bara räknas som granne till (y_i) om:

[
|i-j| \le w_z
]

och samtidigt

[
d(y_i, y_j) \le \varepsilon.
]

Alltså definieras grannmängden:

[
\mathcal{N}_\varepsilon(i) =
{j : d(y_i,y_j)\le \varepsilon ;\wedge; |i-j|\le w_z}.
]

### 6.2 DBSCAN-regler

* En punkt (i) är **core** om (|\mathcal{N}_\varepsilon(i)| \ge \text{minPts}).
* Punkter som är densitetsnåbara från en corepunkt hamnar i samma kluster.
* Punkter som inte är nåbara klassas som “noise” (kan ändå hanteras separat).

**Varför temporal DBSCAN här?**

* Du undviker att en slice i början av volymen klustras ihop med en liknande slice långt senare om du vill ha “lokal” segmentering i z.
* Du får ofta kluster som motsvarar “tillstånd” över sammanhängande z-intervall.

---

## 7. Pseudokod (flödet end-to-end)

Pseudokod med tydliga parametrar.

```text
INPUT:
  Images I[1..N], each I[z] ∈ ℝ^{H×W}

HYPERPARAMETERS:
  (h, w)          # downsample size
  σ_blur          # optional pre-blur sigma (can be 0)
  grad_operator   # e.g. Sobel kernels Kx, Ky
  r               # SVD components kept
  eps             # DBSCAN epsilon
  minPts          # DBSCAN min points
  wz              # temporal window in index units (lookaround)

OUTPUT:
  cluster_id[1..N]  # -1 for noise
  Y[1..N] ∈ ℝ^r     # embeddings (optional)

PROCEDURE:

# ----- Feature extraction -----
for z in 1..N:
    I_ds  = Downsample(I[z], target=(h,w))
    if σ_blur > 0:
        I_ds = GaussianBlur(I_ds, σ_blur)

    Gx = Convolve(I_ds, Kx)
    Gy = Convolve(I_ds, Ky)
    M  = sqrt(Gx ⊙ Gx + Gy ⊙ Gy)          # gradient magnitude

    x[z] = vec(M)                          # x[z] ∈ ℝ^{p}, p=h*w

# ----- Build data matrix -----
A = stack_rows(x[1], x[2], ..., x[N])       # A ∈ ℝ^{N×p}
μ = column_mean(A)                          # μ ∈ ℝ^{p}
Ac = A - 1*μᵀ                               # center columns

# ----- SVD / PCA embedding -----
Compute truncated SVD of Ac:
    Ac ≈ U_r Σ_r V_rᵀ
where V_r ∈ ℝ^{p×r}

for z in 1..N:
    y[z] = (x[z] - μ)ᵀ * V_r                # y[z] ∈ ℝ^{r}

# ----- Temporal DBSCAN -----
Initialize cluster_id[z] = UNVISITED for all z
cluster = 0

function TemporalNeighbors(i):
    N_i = empty list
    for j from max(1, i-wz) to min(N, i+wz):
        if distance(y[i], y[j]) ≤ eps:
            append j to N_i
    return N_i

for i in 1..N:
    if cluster_id[i] != UNVISITED:
        continue

    Ni = TemporalNeighbors(i)

    if |Ni| < minPts:
        cluster_id[i] = NOISE    # e.g. -1
        continue

    cluster = cluster + 1
    cluster_id[i] = cluster

    # Expand cluster
    seed_set = Ni
    while seed_set not empty:
        j = pop(seed_set)

        if cluster_id[j] == NOISE:
            cluster_id[j] = cluster

        if cluster_id[j] != UNVISITED:
            continue

        cluster_id[j] = cluster
        Nj = TemporalNeighbors(j)

        if |Nj| ≥ minPts:
            seed_set = seed_set ∪ Nj       # union (avoid duplicates)

return cluster_id, y
```

---

## 8. Praktiska parametrar att ratta (och hur de påverkar)

* **(h,w)**: mindre ⇒ snabbare, men tappar små objekt. För 1/50-area objekt: börja med 256×256 om original är ~1k×1k.
* **σ_blur**: 0.5–1.5 ger ofta stabilare gradient utan att sudda bort objekt.
* **r**: 10–50. För CT-slices: 20 är ofta en bra start.
* **eps**: styr kluster-kompakthet; välj via k-dist-plot eller percentil av närmaste-granne-avstånd i Y.
* **minPts**: 5–20 beroende på hur många slices du vill kräva för ett “tillstånd”.
* **wz**: 10–50 slices, beroende på hur lokala dina segment är.

---

## 9. Kommentar om “reduktion” efter klustring

När du har `cluster_id[z]` kan du reducera datasetet genom att välja representanter:

* per kluster: **medoid** (minimerar summan av avstånd i embeddingrummet),
* eller per kluster och per z-intervall: välj t.ex. 1 bild var (k):te slice inom klustret,
* och behåll alltid klusterkanter (för att fånga övergångar).

---

Om du vill kan jag i nästa steg:

1. visa hur du väljer `eps` systematiskt (k-dist/percentil), och
2. ge en Julia-nära implementation (utan externa ML-beroenden) inklusive medoid-val för dataset-reduktion.

