#include "output/exr_writer.h"

#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfMultiPartOutputFile.h>
#include <OpenEXR/ImfOutputPart.h>
#include <OpenEXR/ImfPartType.h>
#include <OpenEXR/ImfStandardAttributes.h>
#include <OpenEXR/ImfStringAttribute.h>
#include <OpenEXR/ImfThreading.h>

#include <half.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <thread>

namespace ucr {

bool writeExr(const std::string& path, const ExrImage& image, std::string* error)
{
    const auto fail = [error](const std::string& why) {
        if (error)
            *error = why;
        return false;
    };
    if (image.width < 1 || image.height < 1 || image.parts.empty())
        return fail("there are no pixels to write");
    const std::string temporary = path + ".part";
    std::error_code ignored;
    try
    {
        Imf::setGlobalThreadCount(int(std::max(1u, std::thread::hardware_concurrency())));
        const Imath::Box2i data(Imath::V2i(image.x, image.y),
                                Imath::V2i(image.x + image.width - 1, image.y + image.height - 1));
        const Imath::Box2i display(Imath::V2i(0, 0), Imath::V2i(std::max(image.displayWidth, image.width) - 1,
                                                                std::max(image.displayHeight, image.height) - 1));
        std::vector<Imf::Header> headers;
        for (const ExrPart& part : image.parts)
        {
            Imf::Header header(display, data, image.pixelAspect);
            header.compression() = Imf::ZIP_COMPRESSION;
            header.setName(part.name);
            header.setType(Imf::SCANLINEIMAGE);
            // The working space: linear Rec.709, OpenEXR's default chromaticities.
            Imf::addChromaticities(header, Imf::Chromaticities());
            for (const ExrChannel& channel : part.channels)
                header.channels().insert(channel.name, Imf::Channel(channel.half ? Imf::HALF : Imf::FLOAT));
            const auto add = [&header](const std::map<std::string, std::string>& metadata) {
                for (const auto& [name, value] : metadata)
                    header.insert(name, Imf::StringAttribute(value));
            };
            if (headers.empty())
                add(image.metadata);
            add(part.metadata);
            headers.push_back(std::move(header));
        }
        {
            Imf::MultiPartOutputFile file(temporary.c_str(), headers.data(), int(headers.size()));
            const size_t pixels = size_t(image.width) * size_t(image.height);
            for (size_t p = 0; p < image.parts.size(); ++p)
            {
                std::vector<std::vector<half>> halves;
                halves.reserve(image.parts[p].channels.size());
                Imf::FrameBuffer buffer;
                for (const ExrChannel& channel : image.parts[p].channels)
                {
                    const char* base = reinterpret_cast<const char*>(channel.data);
                    size_t size = sizeof(float), stride = channel.pixelStride;
                    if (channel.half)
                    {
                        std::vector<half>& converted = halves.emplace_back(pixels);
                        for (size_t i = 0; i < pixels; ++i)
                            converted[i] = half(std::clamp(channel.data[i * channel.pixelStride], -65504.0f, 65504.0f));
                        base = reinterpret_cast<const char*>(converted.data());
                        size = sizeof(half);
                        stride = 1;
                    }
                    const ptrdiff_t x = ptrdiff_t(size * stride), y = x * image.width;
                    // Slices are addressed by the data window's coordinates.
                    buffer.insert(channel.name,
                                  Imf::Slice(channel.half ? Imf::HALF : Imf::FLOAT,
                                             const_cast<char*>(base) - image.x * x - image.y * y, size_t(x), size_t(y)));
                }
                Imf::OutputPart part(file, int(p));
                part.setFrameBuffer(buffer);
                part.writePixels(image.height);
            }
        }
        std::filesystem::rename(temporary, path);
        return true;
    }
    catch (const std::exception& exception)
    {
        std::filesystem::remove(temporary, ignored);
        return fail(exception.what());
    }
}

}  // namespace ucr
