# reduce_images
reduce_images reducerar en bildsekvens genom att hitta bilder som skiljer sig åt enligt SSIM (Structural Similarity Index). Resultatet blir en mindre mängd bilder med tillhörande metadata och en video som visar förändringarna.
## 1. Rust (installation och körning)

### 1.1 Bygg och kör
Krav:
- Rust (https://www.rust-lang.org/tools/install)
- ffmpeg i PATH (för att skapa mp4)

Körning:
```bash
cd rust
cargo run --release
```

Programmet läser `ssim.json` i aktuell katalog eller dess parent. Se till att `ssim.json` ligger i repo-roten (samma som denna README) eller i `rust/`.
## 2. Julia (installation och körning)

### 2.1 Installera Julia (juliaup)

Linux/macOS:
```bash
curl -fsSL https://install.julialang.org | sh
```

Windows (PowerShell):
```powershell
winget install --name Julia --id Julia -e
```

Efter installation kan du kontrollera att `julia` fungerar:
```bash
julia --version
```

### 2.2 Hur man kör `reduce_images.jl`
1. Installera beroenden:
   ```bash
   julia install.jl
   ```
2. Kör analysen:
   ```bash
   julia reduce_images.jl
   ```

Du kan också köra filen från Julia‑REPL, vilket är snabbare om du kör flera gånger eftersom Julia då redan är startad och har kompilerat delar av koden.

Starta REPL:
```bash
julia
```

Kör filen i REPL:
```julia
include("reduce_images.jl")
```

Om du ändrar kod eller vill köra om, kör `include` igen i samma REPL‑session.

## 3. `ssim.json` och parametrar
Filen `ssim.json` styr import och SSIM-analys. Exempel:
```json
{
  "import": {
    "name_prefix": "my_run_",
    "image_size": [256, 256],
    "image_dir": "./images/",
    "save_dir": "./output/"
  },
  "ssim": {
    "threshold": 0.15,
    "quantile": 0.01,
    "epsilon": 3.0,
    "min_neighbors": 5
  }
}
```

Parametrarnas effekt:
- `image_size`: bilderna skalas om innan analys, påverkar detaljnivå och hastighet.
- `threshold`: högre värde ger färre bilder (kräver större skillnad för att acceptera ny bild).
- `quantile`: styr hur låg SSIM som räknas som skillnad i en pixel; lägre värde fångar mer extrema skillnader.
- `epsilon`: klustringsradie för DBSCAN i pixelkoordinater; större värde ger större kluster.
- `min_neighbors`: minsta antal pixlar för att bilda kluster; högre värde filtrerar bort små förändringar.
- `image_dir`/`save_dir`: var bilderna läses in och var resultatet sparas.

## 4. Output och `save_dir`
I `save_dir` skapas följande:
- `images.jld2`: innehåller importerade bilder, filnamn och inställningar.
- `ssid_result.json`: metadata för reduceringen, bl.a. valda filnamn, index och klustercentra.
- `ssid_result.mp4`: video som visar bild `i`, en binär klusterbild, och bild `i+1` för varje par.

## 5. Structural Similarity Index (SSIM)
SSIM är ett mått på likhet mellan två bilder som tar hänsyn till luminans, kontrast och struktur. Det används ofta för att uppskatta upplevd bildkvalitet och för att jämföra bilder mer robust än pixel-för-pixel-differens.

Mer information:
- https://en.wikipedia.org/wiki/Structural_similarity_index_measure



## 7 Output
I `save_dir` skapas:
- `images.bin`: binär cache med nedskalade gråskalebilder (Rust-format).
- `ssid_result.json`: metadata (valda filer, index och klustercentra).
- `ssid_result.mp4`: video med bild i, klusterbild, och bild i+1.
