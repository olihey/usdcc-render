// rendererHints.json against what the delegate lists: every setting in one group, with a description, and
// nothing named that is not there. usdcc shows a setting no group names under "Other", and drops a range
// or choices that leave the setting's own default out, so neither would be noticed there. Also what else
// the delegate tells usdcc: which outputs of a material it reads.
#include <pxr/base/js/json.h>
#include <pxr/base/js/value.h>
#include <pxr/base/plug/plugin.h>
#include <pxr/base/plug/registry.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/rendererPlugin.h>
#include <pxr/imaging/hd/rendererPluginHandle.h>
#include <pxr/imaging/hd/rendererPluginRegistry.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

const TfToken kPlugin("HdUcrRendererPlugin");
int failures = 0;

void check(bool ok, const std::string& what)
{
    if (ok)
        return;
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
}

const JsValue* member(const JsObject& object, const char* key)
{
    const auto found = object.find(key);
    return found == object.end() ? nullptr : &found->second;
}

std::string text(const JsObject& object, const char* key)
{
    const JsValue* value = member(object, key);
    return value && value->IsString() ? value->GetString() : std::string();
}

void checkSetting(const std::string& key, const JsObject& hint, const VtValue& defaultValue)
{
    for (auto const& [name, value] : hint)
        check(name == "label" || name == "help" || name == "min" || name == "max" || name == "choices",
              key + " has an unknown member " + name);
    check(!text(hint, "label").empty(), key + " has no label");
    check(!text(hint, "help").empty(), key + " has no help");

    const JsValue* minimum = member(hint, "min");
    const JsValue* maximum = member(hint, "max");
    const bool number = defaultValue.IsHolding<int>() || defaultValue.IsHolding<float>();
    check(number == bool(minimum), key + (number ? " is a number without a min" : " has a min and is no number"));
    check(number || !maximum, key + " has a max and is no number");
    if (number)
    {
        const double value = VtValue::Cast<double>(defaultValue).UncheckedGet<double>();
        check(!minimum || value >= minimum->GetReal(), key + ": its default is below min");
        check(!maximum || value <= maximum->GetReal(), key + ": its default is above max");
    }

    if (const JsValue* choices = member(hint, "choices"))
    {
        check(choices->IsArrayOf<std::string>(), key + ": its choices are not texts");
        check(defaultValue.IsHolding<std::string>(), key + " has choices and is no text");
        if (choices->IsArrayOf<std::string>() && defaultValue.IsHolding<std::string>())
        {
            const std::vector<std::string> all = choices->GetArrayOf<std::string>();
            check(std::count(all.begin(), all.end(), defaultValue.UncheckedGet<std::string>()) == 1,
                  key + ": its default is not one of its choices");
        }
    }
}

}  // namespace

int main()
{
    const PlugPluginPtr plugin = PlugRegistry::GetInstance().GetPluginWithName("hdUcr");
    if (!plugin)
    {
        std::printf("FAIL OpenUSD did not find hdUcr\n");
        return 1;
    }
    const std::string path = plugin->GetResourcePath() + "/rendererHints.json";
    std::ifstream file(path);
    JsParseError error;
    const JsValue root = file ? JsParseStream(file, &error) : JsValue();
    if (!root.IsObject())
    {
        std::printf("FAIL %s: line %u: %s\n", path.c_str(), error.line, error.reason.c_str());
        return 1;
    }
    const JsObject& hints = root.GetJsObject();
    check(text(hints, "renderer") == kPlugin.GetString(), "the hints are for another renderer");

    std::map<std::string, VtValue> listed;
    {
        HdRendererPluginHandle renderer =
            HdRendererPluginRegistry::GetInstance().GetOrCreateRendererPlugin(kPlugin);
        HdRenderDelegate* delegate = renderer ? renderer->CreateRenderDelegate() : nullptr;
        if (!delegate)
        {
            std::printf("FAIL no render delegate\n");
            return 1;
        }
        for (HdRenderSettingDescriptor const& descriptor : delegate->GetRenderSettingDescriptors())
            listed[descriptor.key.GetString()] = descriptor.defaultValue;
        // usdcc's material preview says of a material with outputs:mtlx:surface alone that the renderer
        // cannot draw it, unless the delegate names mtlx. The empty one is outputs:surface.
        check(delegate->GetMaterialRenderContexts() == TfTokenVector{TfToken("mtlx"), TfToken()},
              "the delegate does not say that it reads outputs:mtlx:surface, then outputs:surface");
        renderer->DeleteRenderDelegate(delegate);
    }
    check(!listed.empty(), "the delegate lists no settings");

    const JsValue* groups = member(hints, "groups");
    const JsValue* settings = member(hints, "settings");
    if (!groups || !groups->IsArray() || !settings || !settings->IsObject())
    {
        std::printf("FAIL no groups or no settings\n");
        return 1;
    }
    std::set<std::string> names, grouped;
    for (JsValue const& each : groups->GetJsArray())
    {
        const std::string name = each.IsObject() ? text(each.GetJsObject(), "name") : std::string();
        check(!name.empty(), "a group has no name");
        check(names.insert(name).second, "the group " + name + " is there twice");
        const JsValue* keys = each.IsObject() ? member(each.GetJsObject(), "keys") : nullptr;
        check(keys && keys->IsArrayOf<std::string>(), "the group " + name + " has no keys");
        if (!keys || !keys->IsArrayOf<std::string>())
            continue;
        for (std::string const& key : keys->GetArrayOf<std::string>())
        {
            check(listed.count(key) == 1, name + " names " + key + ", which the delegate does not list");
            check(grouped.insert(key).second, key + " is named twice");
        }
    }

    const JsObject& described = settings->GetJsObject();
    for (auto const& [key, defaultValue] : listed)
    {
        check(grouped.count(key) == 1, key + " is in no group");
        const auto hint = described.find(key);
        check(hint != described.end() && hint->second.IsObject(), key + " is not described");
        if (hint != described.end() && hint->second.IsObject())
            checkSetting(key, hint->second.GetJsObject(), defaultValue);
    }
    for (auto const& [key, hint] : described)
        check(listed.count(key) == 1, key + " is described and the delegate does not list it");

    std::printf("%zu settings in %zu groups, %d failures\n", listed.size(), names.size(), failures);
    return failures ? 1 : 0;
}
