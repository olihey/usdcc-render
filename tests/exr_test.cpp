// The files ucr writes for tests/scenes/m5_products.usda, read back with OpenEXR: parts,
// channels, windows, Cryptomatte's attributes, and that the crop shows what the whole image
// has there. Then a dome seen and hidden, and its render passes, with tests/scenes/render_passes.usda.
#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputPart.h>
#include <OpenEXR/ImfMultiPartInputFile.h>
#include <OpenEXR/ImfStringAttribute.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

struct File
{
    Imath::Box2i data, display;
    std::map<std::string, int> parts;                  // channels by part
    std::map<std::string, std::vector<float>> pixels;  // by channel, halves as floats
    std::map<std::string, std::string> metadata;       // the first part's
    float at(const std::string& channel, int x, int y) const
    {
        return pixels.at(channel)[size_t(y - data.min.y) * size_t(data.max.x - data.min.x + 1) + size_t(x - data.min.x)];
    }
};

File read(const std::string& path)
{
    File result;
    Imf::MultiPartInputFile file(path.c_str());
    for (int p = 0; p < file.parts(); ++p)
    {
        const Imf::Header& header = file.header(p);
        result.data = header.dataWindow();
        result.display = header.displayWindow();
        const size_t width = size_t(result.data.max.x - result.data.min.x + 1);
        const size_t height = size_t(result.data.max.y - result.data.min.y + 1);
        Imf::FrameBuffer frame;
        int channels = 0;
        for (auto c = header.channels().begin(); c != header.channels().end(); ++c, ++channels)
        {
            std::vector<float>& pixels = result.pixels[c.name()];
            pixels.resize(width * height);
            char* base = reinterpret_cast<char*>(pixels.data()) -
                         (ptrdiff_t(result.data.min.x) + ptrdiff_t(result.data.min.y) * ptrdiff_t(width)) * 4;
            frame.insert(c.name(), Imf::Slice(Imf::FLOAT, base, 4, 4 * width));
        }
        Imf::InputPart part(file, p);
        part.setFrameBuffer(frame);
        part.readPixels(result.data.min.y, result.data.max.y);
        result.parts[header.name()] = channels;
        if (p == 0)
            for (auto a = header.begin(); a != header.end(); ++a)
                if (const auto* text = dynamic_cast<const Imf::StringAttribute*>(&a.attribute()))
                    result.metadata[a.name()] = text->value();
    }
    return result;
}

// Runs ucr on the scene and gives back what it says, with its result. Which backend rendered, or why one could
// not, is printed here too, where CTest looks for it (ucr_test_env).
std::pair<bool, std::string> run(const std::string& ucr, const std::string& arguments, const std::string& stage)
{
    std::string command = "\"" + ucr + "\" " + arguments + " \"" + stage + "\" > ucr.log 2>&1";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const bool ok = std::system(command.c_str()) == 0;
    std::ifstream file("ucr.log");
    std::string said;
    for (std::string line; std::getline(file, line); said += line + "\n")
        if (line.find("usdcc Render: ") != std::string::npos)
            std::printf("%s\n", line.c_str());
    return {ok, said};
}

bool exists(const std::string& path) { return std::ifstream(path).good(); }

// The covered part of an image, and the largest difference to another.
double coverage(const File& file)
{
    double sum = 0.0;
    for (const float a : file.pixels.at("A"))
        sum += a;
    return sum / double(file.pixels.at("A").size());
}

double difference(const File& a, const File& b)
{
    double most = a.pixels.at("R").size() == b.pixels.at("R").size() ? 0.0 : 1.0;
    for (const char* channel : {"R", "G", "B", "A"})
        for (size_t i = 0; most < 1.0 && i < a.pixels.at(channel).size(); ++i)
            most = std::max(most, std::abs(double(a.pixels.at(channel)[i]) - b.pixels.at(channel)[i]));
    return most;
}

// A dome behind the scene is in the image and its alpha, unless --hide-dome takes it out.
void testHideDome(const std::string& ucr)
{
    std::ofstream stage("domed.usda");
    stage << "#usda 1.0\n"
             "def Camera \"Camera\"\n{\n    double3 xformOp:translate = (0, 0, 10)\n"
             "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
             "def Cube \"Cube\"\n{\n}\n"
             "def DomeLight \"Dome\"\n{\n    color3f inputs:color = (0.2, 0.4, 0.6)\n}\n";
    stage.close();
    for (const char* name : {"dome_seen.exr", "dome_hidden.exr"})
        std::remove(name);
    const std::string usual = "-q -r 64x48 -n 4 -a depth ";
    check(run(ucr, usual + "-o dome_seen.exr", "domed.usda").first &&
              run(ucr, usual + "--hide-dome -o dome_hidden.exr", "domed.usda").first,
          "ucr renders a dome, seen and hidden");
    const File seen = read("dome_seen.exr"), hidden = read("dome_hidden.exr");
    // A corner, and the middle of the cube.
    check(seen.at("A", 0, 0) == 1.0f && std::abs(seen.at("B", 0, 0) - 0.6f) < 1e-3f, "a dome is seen with alpha 1");
    check(hidden.at("A", 0, 0) == 0.0f && hidden.at("B", 0, 0) == 0.0f, "--hide-dome leaves alpha 0 there");
    check(hidden.at("A", 32, 24) == 1.0f && hidden.at("B", 32, 24) > 0.05f &&
              hidden.at("B", 32, 24) == seen.at("B", 32, 24),
          "and the light as it was");
}

// A camera's back plate is for a viewport: a frame of ucr has it behind the scene only with --back-plates.
void testBackPlates(const std::string& ucr)
{
    // A Radiance .hdr of four texels of (0.5, 0.25, 1).
    std::ofstream image("plate.hdr", std::ios::binary);
    image << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n";
    for (int texel = 0; texel < 4; ++texel)
        image.write("\x40\x20\x80\x81", 4);
    image.close();
    std::ofstream stage("plated.usda");
    stage << "#usda 1.0\n"
             "def Camera \"Camera\" (\n    prepend apiSchemas = [\"BackPlateAPI:plate\"]\n)\n{\n"
             "    float focusDistance = 20\n    asset backPlate:plate:image = @plate.hdr@\n"
             // A plate is as large as the camera's aperture: of the frame's shape here, so that it fills it.
             "    float horizontalAperture = 24\n    float verticalAperture = 18\n"
             "    double3 xformOp:translate = (0, 0, 10)\n"
             "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
             "def Cube \"Cube\"\n{\n}\n"
             "def DomeLight \"Dome\"\n{\n    color3f inputs:color = (0.2, 0.4, 0.6)\n}\n";
    stage.close();
    for (const char* name : {"plate_off.exr", "plate_on.exr", "plate_set.exr"})
        std::remove(name);
    const std::string usual = "-q -r 64x48 -n 4 -a depth ";
    check(run(ucr, usual + "-o plate_off.exr", "plated.usda").first &&
              run(ucr, usual + "--back-plates -o plate_on.exr", "plated.usda").first &&
              run(ucr, usual + "--set backPlates=true -o plate_set.exr", "plated.usda").first,
          "ucr renders a camera with a back plate, without it and with it");
    const File off = read("plate_off.exr"), on = read("plate_on.exr"), set = read("plate_set.exr");
    // A corner, and the middle of the cube.
    check(off.at("A", 0, 0) == 1.0f && std::abs(off.at("B", 0, 0) - 0.6f) < 1e-3f, "without it the dome is behind the scene");
    check(on.at("A", 0, 0) == 1.0f && std::abs(on.at("R", 0, 0) - 0.5f) < 1e-3f && std::abs(on.at("G", 0, 0) - 0.25f) < 1e-3f &&
              std::abs(on.at("B", 0, 0) - 1.0f) < 1e-3f,
          "--back-plates has the plate there: (" + std::to_string(on.at("R", 0, 0)) + ", " + std::to_string(on.at("G", 0, 0)) +
              ", " + std::to_string(on.at("B", 0, 0)) + ", " + std::to_string(on.at("A", 0, 0)) + ")");
    check(on.at("A", 32, 24) == 1.0f && on.at("B", 32, 24) > 0.05f && on.at("B", 32, 24) == off.at("B", 32, 24),
          "and the cube as it was");
    check(difference(on, set) == 0.0, "--set backPlates=true is the same");
}

void testRenderPasses(const std::string& ucr, const std::string& stage)
{
    const char* const files[] = {"shot.0001.exr",      "shot_set.0001.exr",  "shot_hero.0001.exr", "shot_comp.0001.exr",
                                 "low.0001.exr",       "low_hero.0001.exr",  "own.0001.exr",       "named_hero.exr",
                                 "render_passes.exr",  "render_passes_bare.exr"};
    for (const char* name : files)
        std::remove(name);
    const auto fails = [&](const std::string& arguments, const std::string& why) {
        const auto [ok, said] = run(ucr, arguments, stage);
        check(!ok && said.find(why) != std::string::npos, "ucr " + arguments + ": " + why);
    };
    fails("--pass /Render/none", "there is no RenderPass prim /Render/none");
    fails("--pass /Render/Main", "there is no RenderPass prim /Render/Main");
    fails("--pass /Render/off", "is not active");
    fails("--pass /Render/denoise", "another program's");
    fails("--pass /Render/wrong", "is not a RenderSettings prim");
    fails("--pass /Render/blind", "prunes the camera /World/Camera");
    fails("--pass /Render/hero --all-passes", "not both");
    fails("-o \"same.<pass>.exr\" --pass /Render/hero --pass /Render/Other/hero", "two render passes write");
    // An error in the last pass, before the first renders.
    fails("-o early.exr --pass /Render/hero --pass /Render/blind", "prunes the camera");
    check(!exists("early_hero.exr"), "nothing is rendered before all passes are read");

    const auto listed = run(ucr, "--list", stage);
    check(listed.first && listed.second.find("pass /Render/denoise") != std::string::npos &&
              listed.second.find("command: denoiser --in") != std::string::npos &&
              listed.second.find("inputs: /Render/hero /Render/set") != std::string::npos,
          "--list has the passes");
    const auto order = run(ucr, "--list --pass /Render/set", stage);
    check(order.first && order.second.find("shot_set.####.exr") != std::string::npos, "and a pass's own files");

    check(run(ucr, "-q -f 1", stage).first && exists("shot.0001.exr") && exists("low.0001.exr"), "without a pass");
    const auto one = run(ucr, "-q -f 1 --pass /Render/hero", stage);
    check(one.first && exists("shot_hero.0001.exr"), "a pass has its name in the file");
    check(run(ucr, "-q -f 1 --pass /Render/set", stage).first, "and another");
    check(run(ucr, "-q -f 1 -s /Render/Bare -o \"named_<pass>.exr\" --pass /Render/hero", stage).first &&
              exists("named_hero.exr"),
          "<pass> says where the name goes");
    const File whole = read("shot.0001.exr"), hero = read("shot_hero.0001.exr"), set = read("shot_set.0001.exr");
    check(coverage(hero) > 0.02 && coverage(hero) < 0.5 * coverage(whole), "the pass's collections apply");
    File sum = hero;
    for (auto& [channel, pixels] : sum.pixels)
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] += set.pixels.at(channel)[i];
    check(difference(sum, whole) < 2e-3, "two matte passes add up to the image");  // halves

    // Phase 4: a product's own settings, and those the command line gives over them.
    const auto samples = [](const File& file) { return file.metadata.at("ucr:samples"); };
    check(samples(whole) == "16" && samples(read("low.0001.exr")) == "4", "a product's ucr: settings are its own");
    check(run(ucr, "-q -f 1:2 -n 8", stage).first && samples(read("shot.0001.exr")) == "8" &&
              samples(read("low.0001.exr")) == "8" && samples(read("low.0002.exr")) == "8",
          "--set goes over them");
    check(run(ucr, "-q -f 1:2", stage).first && samples(read("shot.0002.exr")) == "16" &&
              samples(read("low.0002.exr")) == "4",
          "and the next frame has them again");
    const auto deep = run(ucr, "--list -s /Render/Deep", stage);
    check(deep.first && deep.second.find("deepRaster") != std::string::npos, "deepRaster is warned of");
    // Settings without products: all they say counts, as with products.
    check(run(ucr, "-q -s /Render/Bare", stage).first, "settings without products");
    const File bare = read("render_passes.exr");
    check(bare.data == Imath::Box2i({40, 0}, {79, 59}) && bare.display == Imath::Box2i({0, 0}, {79, 59}),
          "their data window");

    const auto all = run(ucr, "-f 1 --all-passes", stage);
    const size_t setAt = all.second.find("shot_set.0001.exr"), compAt = all.second.find("shot_comp.0001.exr");
    // blind, wrong and a second hero are errors of the stage: --all-passes says so too.
    check(!all.first && all.second.find("/Render/denoise is another program's") != std::string::npos &&
              all.second.find("/Render/toon is for HdStormRendererPlugin") != std::string::npos,
          "--all-passes leaves out others' passes and says so");
    check(setAt == std::string::npos && compAt == std::string::npos, "and renders none when one is wrong");
}

// The same with the passes that are right.
void testAllPasses(const std::string& ucr, const std::string& stage)
{
    std::ofstream good("good_passes.usda");
    good << "#usda 1.0\n(\n    subLayers = [@" << stage << "@]\n)\n"
         << "over \"Render\"\n{\n";
    for (const char* name : {"blind", "wrong"})
        good << "    over \"" << name << "\" (active = false)\n    {\n    }\n";
    good << "    over \"Other\" (active = false)\n    {\n    }\n}\n";
    good.close();
    for (const char* name : {"shot_set.0001.exr", "shot_hero.0001.exr", "shot_comp.0001.exr"})
        std::remove(name);
    const auto [ok, said] = run(ucr, "-f 1 --all-passes", "good_passes.usda");
    const size_t set = said.find("shot_set.0001.exr"), hero = said.find("shot_hero.0001.exr"),
                 comp = said.find("shot_comp.0001.exr");
    check(ok && exists("shot_set.0001.exr") && exists("shot_hero.0001.exr") && exists("shot_comp.0001.exr"),
          "--all-passes renders each");
    check(comp != std::string::npos && set < comp && hero < comp, "after those it has as inputs");
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
        return 2;
    const std::string ucr = argv[1], stage = argv[2];
    // It writes where it is started: the test's own folder.
    for (const char* name : {"main.0001.exr", "main.0002.exr", "crop.0001.exr", "crop.0002.exr"})
        std::remove(name);
    std::string command = "\"" + ucr + "\" -q -f 1:2 \"" + stage + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";  // cmd takes the outermost quotes away
#endif
    check(std::system(command.c_str()) == 0, "ucr renders two frames");
    try
    {
        const File whole = read("main.0001.exr"), crop = read("crop.0001.exr");
        read("main.0002.exr");
        read("crop.0002.exr");
        const std::map<std::string, int> parts = {{"color", 4},  {"depth", 1},        {"normal", 3},        {"direct", 3},
                                                  {"indirect", 3}, {"displayColor", 3}, {"cryptoObject", 12}, {"cryptoMaterial", 12}};
        check(whole.parts == parts, "a part for each render var");
        check(whole.data == Imath::Box2i({0, 0}, {319, 239}) && whole.display == whole.data, "the whole image's windows");
        check(crop.data == Imath::Box2i({80, 0}, {239, 119}) && crop.display == whole.display, "the crop's windows");

        double sum = 0.0, apart = 0.0, depth = 0.0;
        size_t edges = 0;
        for (int y = 0; y < 240; ++y)
            for (int x = 0; x < 320; ++x)
                sum = std::max(sum, std::abs(double(whole.at("direct.R", x, y)) + whole.at("indirect.R", x, y) - whole.at("R", x, y)) /
                                        (0.05 + whole.at("R", x, y)));
        for (int y = 0; y < 120; ++y)
            for (int x = 80; x < 240; ++x)
            {
                apart += double(crop.at("R", x, y)) - whole.at("R", x, y);
                const double d = std::abs(double(crop.at("depth.Y", x, y)) - whole.at("depth.Y", x, y));
                depth = std::max(depth, d);
                edges += d > 1e-3;
            }
        check(sum < 5e-3, "direct and indirect light add up to the image");
        // Its samples are others, but the first of each pixel goes through its centre in both.
        check(edges == 0, "the crop's depth is the whole image's there (largest difference " + std::to_string(depth) + ")");
        check(std::abs(apart) / (160 * 120) < 5e-3, "and its light");

        int layers = 0, manifests = 0;
        for (const auto& [name, value] : whole.metadata)
            if (name.rfind("cryptomatte/", 0) == 0)
            {
                layers += value == "cryptoObject" || value == "cryptoMaterial";
                manifests += value.find("/World/") != std::string::npos;
            }
        check(layers == 2 && manifests == 2, "Cryptomatte's layers and manifests");
        check(crop.metadata.count("cryptomatte/1a4aca8/name") == 0, "and none where there is no Cryptomatte");
    }
    catch (const std::exception& error)
    {
        check(false, error.what());
    }
    try
    {
        testHideDome(ucr);
        testBackPlates(ucr);
        if (argc > 3)
        {
            testRenderPasses(ucr, argv[3]);
            testAllPasses(ucr, argv[3]);
        }
    }
    catch (const std::exception& error)
    {
        check(false, error.what());
    }
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
