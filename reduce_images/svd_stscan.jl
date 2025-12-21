using Images
using ProgressMeter
import Pipe.@pipe as @p
function load_images(dir, w, h)
    X = []
    @showprogress for fp ∈ readdir(dir, join=true)
        if endswith(fp, ".jpg")
            x = @p load(fp) |> Gray.(_) |> imresize(_, w, h)
            push!(X, x)
        end
    end
    X
end

# ========
#   MAIN
# ========
dir = "/home/tomas/repos/FA2IR_dev/orgdata/Ericsson_DUT1/DUT1-good/"
X = load_images(dir, 128, 128)
