// The files ucr writes for tests/scenes/m5_products.usda, read back with OpenEXR: parts,
// channels, windows, Cryptomatte's attributes, and that the crop shows what the whole image
// has there.
#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputPart.h>
#include <OpenEXR/ImfMultiPartInputFile.h>
#include <OpenEXR/ImfStringAttribute.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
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
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
