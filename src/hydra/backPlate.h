// A camera's back plates (UsdGeomBackPlateAPI): images on cards that go with the camera. They are put
// behind the image of the scene where its alpha lets them through (docs/ARCHITECTURE.md §4.10).
#pragma once

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/usd/sdf/path.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// One plate as a view shows it.
struct HdUcrBackPlate
{
    // From the card's own space, in which it is size[0] wide along x and size[1] high along y round the
    // origin, to the space of the camera the view is through (own), or to the world (another camera's).
    GfMatrix4d place{1.0};
    bool own = true;
    GfVec2f size{0.0f};
    std::string image, alphaImage;
    // (value * slope + offset) ^ power, of each channel.
    GfVec3f slope{1.0f}, offset{0.0f}, power{1.0f};

    bool operator==(HdUcrBackPlate const& other) const
    {
        return place == other.place && own == other.own && size == other.size && image == other.image &&
               alphaImage == other.alphaImage && slope == other.slope && offset == other.offset && power == other.power;
    }
    bool operator!=(HdUcrBackPlate const& other) const { return !(*this == other); }
};

// The plates a view through a camera prim shows: the camera's own that are not muted, and those of the
// other cameras that say all cameras see them. As OpenUSD's HdsiBackPlateSceneIndex places a plate: at the
// camera's focus distance, as large as its view there times the plate's scale, turned about its middle
// and moved from there.
std::vector<HdUcrBackPlate> HdUcrReadBackPlates(HdSceneIndexBaseRefPtr const& sceneIndex, SdfPath const& camera,
                                                SdfPathVector const& cameras);

// The plates of a view as an image to put behind the one of the scene. It keeps the image, and the files
// it read for it, for as long as the view shows the same.
class HdUcrBackdrop
{
public:
    // Premultiplied RGBA for each pixel of a frame, rows from the bottom; null when no plate is shown.
    // ndc: pixel (x, y) is at ((x + 0.5) * ndc[0] + ndc[2], (y + 0.5) * ndc[1] + ndc[3]) of the projection.
    // An image's colours are brought to workingColorSpace.
    std::shared_ptr<const std::vector<float>> Get(std::vector<HdUcrBackPlate> const& plates,
                                                  GfMatrix4d const& worldToView, GfMatrix4d const& projection,
                                                  const float ndc[4], int width, int height,
                                                  std::string const& workingColorSpace);

private:
    // An image as RGBA floats, rows from the bottom, and again at half the size down to one texel.
    struct Level
    {
        int width = 0, height = 0;
        std::vector<float> texels;
    };
    struct Picture
    {
        std::vector<Level> levels;
        bool grey = false;  // of one channel
    };
    std::shared_ptr<const Picture> _Picture(std::string const& path, bool color);

    std::map<std::pair<std::string, bool>, std::shared_ptr<const Picture>> _pictures;
    std::string _workingColorSpace;
    // What the image kept is of.
    std::vector<HdUcrBackPlate> _plates;
    std::vector<GfMatrix4d> _toClip;
    float _ndc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int _width = 0, _height = 0;
    std::shared_ptr<const std::vector<float>> _image;
};

PXR_NAMESPACE_CLOSE_SCOPE
