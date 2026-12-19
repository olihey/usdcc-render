#include "core/lpe.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace ucr {
namespace {

// The symbols an expression is over: the camera, the events inside a path, then what ends one.
// A set of them is a mask.
using Symbols = uint64_t;
constexpr unsigned kEmission = UCR_LPE_EVENTS;
constexpr unsigned kLight = kEmission + 1;                       // and a symbol a group
constexpr unsigned kDome = kLight + UCR_LPE_LIGHT_GROUPS;        // and a symbol a group
constexpr unsigned kCamera = kDome + UCR_LPE_LIGHT_GROUPS;
constexpr unsigned kSymbolCount = kCamera + 1;
constexpr Symbols kAll = (Symbols(1) << kSymbolCount) - 1;
constexpr size_t kMaxStates = 4096;
constexpr int kMaxRepeat = 64;

constexpr Symbols bit(unsigned symbol) { return Symbols(1) << symbol; }
constexpr Symbols kLights = ((bit(UCR_LPE_LIGHT_GROUPS) - 1) << kLight) | ((bit(UCR_LPE_LIGHT_GROUPS) - 1) << kDome);
constexpr Symbols kDomes = (bit(UCR_LPE_LIGHT_GROUPS) - 1) << kDome;
constexpr Symbols kReflect = 0x7, kTransmit = 0x38, kVolume = bit(UCR_LPE_VOLUME);
constexpr Symbols kDiffuse = 0x09, kGlossy = 0x12, kSpecular = 0x24;

// Thompson's construction: each piece has one way in and one out.
struct Nfa
{
    struct State
    {
        Symbols on = 0;  // the symbols that lead to next
        int next = -1;
        std::vector<int> free;  // reached without a symbol
    };
    std::vector<State> states;
    int add()
    {
        states.emplace_back();
        if (states.size() > 16 * kMaxStates)
            throw std::runtime_error("it is too large");
        return int(states.size()) - 1;
    }
};
struct Piece
{
    int in, out;
};

class Parser
{
public:
    Parser(const std::string& text, const std::vector<std::string>& groups, Nfa* nfa)
        : _text(text), _groups(groups), _nfa(*nfa)
    {
    }

    // It names a light group no light is in, so it may well match nothing.
    bool unknownGroup() const { return _unknownGroup; }

    Piece parse()
    {
        const Piece all = alternatives();
        if (peek() != '\0')
            fail(std::string("'") + peek() + "' is out of place");
        return all;
    }

private:
    [[noreturn]] void fail(const std::string& why) const
    {
        throw std::runtime_error(why + " (character " + std::to_string(_at + 1) + ")");
    }
    char peek()
    {
        while (_at < _text.size() && (_text[_at] == ' ' || _text[_at] == '\t'))
            ++_at;
        return _at < _text.size() ? _text[_at] : '\0';
    }
    bool take(char c)
    {
        if (peek() != c)
            return false;
        ++_at;
        return true;
    }

    Piece alternatives()
    {
        Piece a = sequence();
        while (take('|'))
        {
            const Piece b = sequence();
            const Piece both{_nfa.add(), _nfa.add()};
            _nfa.states[both.in].free = {a.in, b.in};
            _nfa.states[a.out].free.push_back(both.out);
            _nfa.states[b.out].free.push_back(both.out);
            a = both;
        }
        return a;
    }

    Piece sequence()
    {
        Piece all{_nfa.add(), -1};
        all.out = all.in;
        for (char c = peek(); c != '\0' && c != '|' && c != ')'; c = peek())
        {
            const Piece next = repeated();
            _nfa.states[all.out].free.push_back(next.in);
            all.out = next.out;
        }
        return all;
    }

    Piece repeated()
    {
        const size_t from = _at;
        Piece piece = single();
        const size_t to = _at;
        for (;;)
        {
            int least, most;  // most -1: no end to it
            const char c = peek();
            if (c == '*')
                least = 0, most = -1;
            else if (c == '+')
                least = 1, most = -1;
            else if (c == '?')
                least = 0, most = 1;
            else if (c == '{')
            {
                ++_at;
                least = number();
                most = take(',') ? (peek() == '}' ? -1 : number()) : least;
                if (peek() != '}')
                    fail("a repeat needs its '}'");
                if (most >= 0 && most < least)
                    fail("a repeat's end is before its start");
            }
            else
                return piece;
            ++_at;
            const size_t after = _at;
            if (_repeated++ > kMaxRepeat)
                fail("too many repeats");
            // Copies are made by reading the piece again.
            const auto copy = [&] {
                _at = from;
                const Piece again = single();
                if (_at != to)
                    fail("only one repeat may follow an event");
                return again;
            };
            Piece all{_nfa.add(), _nfa.add()};
            int at = all.in;
            for (int i = 0; i < least; ++i)
            {
                const Piece one = copy();
                _nfa.states[at].free.push_back(one.in);
                at = one.out;
            }
            if (most < 0)
            {
                const Piece one = copy();
                const int loop = _nfa.add();
                _nfa.states[at].free.push_back(loop);
                _nfa.states[loop].free = {one.in, all.out};
                _nfa.states[one.out].free.push_back(loop);
            }
            else
            {
                for (int i = least; i < most; ++i)
                {
                    const Piece one = copy();
                    _nfa.states[at].free.push_back(all.out);
                    _nfa.states[at].free.push_back(one.in);
                    at = one.out;
                }
                _nfa.states[at].free.push_back(all.out);
            }
            _at = after;
            piece = all;
        }
    }

    int number()
    {
        int value = 0;
        if (peek() < '0' || peek() > '9')
            fail("a repeat needs a number");
        while (peek() >= '0' && peek() <= '9')
        {
            value = value * 10 + (_text[_at++] - '0');
            if (value > kMaxRepeat)
                fail("a repeat is at most " + std::to_string(kMaxRepeat));
        }
        return value;
    }

    Piece single()
    {
        if (take('('))
        {
            const Piece inner = alternatives();
            if (!take(')'))
                fail("a '(' needs its ')'");
            return inner;
        }
        const Symbols on = peek() == '[' ? oneOf() : event();
        const Piece piece{_nfa.add(), _nfa.add()};
        _nfa.states[piece.in].on = on;
        _nfa.states[piece.in].next = piece.out;
        return piece;
    }

    Symbols oneOf()
    {
        take('[');
        const bool inverted = take('^');
        Symbols any = 0;
        while (peek() != ']')
        {
            if (peek() == '\0')
                fail("a '[' needs its ']'");
            any |= event();
        }
        take(']');
        return inverted ? kAll & ~any & ~bit(kCamera) : any;
    }

    // One letter, '.', or <event scattering 'label'>.
    Symbols event()
    {
        const char c = peek();
        if (c != '<')
        {
            ++_at;
            switch (c)
            {
            case 'D': return kDiffuse;
            case 'G': return kGlossy;
            case 'S': return kSpecular;
            case 's': return 0;  // straight on: cut-outs are passed without an event
            default:
                --_at;
                return type();
            }
        }
        ++_at;
        Symbols on = peek() == '[' ? group([this] { return type(); }) : type();
        if (peek() != '>' && peek() != '\'')
            on &= peek() == '[' ? group([this] { return scattering(); }) : scattering();
        if (take('\''))
        {
            std::string label;
            while (_at < _text.size() && _text[_at] != '\'')
                label += _text[_at++];
            if (!take('\''))
                fail("a label needs its closing '");
            if ((on & kLights) == 0)
                fail("only lights have labels here");
            const auto found = std::find(_groups.begin(), _groups.end(), label);
            const size_t index = size_t(found - _groups.begin()) + 1;
            // A group no light is in matches nothing: the scene may get such a light later.
            _unknownGroup |= found == _groups.end();
            on = found == _groups.end() || index >= UCR_LPE_LIGHT_GROUPS
                     ? 0
                     : on & (bit(kLight + unsigned(index)) | bit(kDome + unsigned(index)));
        }
        if (!take('>'))
            fail("a '<' needs its '>'");
        return on;
    }

    template <class Letter>
    Symbols group(Letter letter)
    {
        take('[');
        const bool inverted = take('^');
        Symbols any = 0;
        while (peek() != ']')
        {
            if (peek() == '\0')
                fail("a '[' needs its ']'");
            any |= letter();
        }
        take(']');
        return inverted ? kAll & ~any : any;
    }

    Symbols type()
    {
        const char c = peek();
        ++_at;
        switch (c)
        {
        case '.': return kAll & ~bit(kCamera);
        case 'C': return bit(kCamera);
        case 'R': return kReflect;
        case 'T': return kTransmit;
        case 'V': return kVolume;
        case 'L': return kLights;
        case 'B': return kDomes;
        case 'O': return bit(kEmission);
        default:
            --_at;
            if (c == '\0')
                fail("it ends too early");
            fail(std::string("'") + c + "' is no event");
        }
    }

    Symbols scattering()
    {
        // Lights, volumes and the camera have no scattering: whatever is asked keeps them.
        constexpr Symbols kOthers = kAll & ~(kReflect | kTransmit);
        const char c = peek();
        ++_at;
        switch (c)
        {
        case '.': return kAll;
        case 'D': return kDiffuse | kOthers;
        case 'G': return kGlossy | kOthers;
        case 'S': return kSpecular | kOthers;
        case 's': return 0;
        default:
            --_at;
            fail("an event's second part is D, G, S or .");
        }
    }

    const std::string& _text;
    const std::vector<std::string>& _groups;
    Nfa& _nfa;
    size_t _at = 0;
    int _repeated = 0;
    bool _unknownGroup = false;
};

// A deterministic automaton over single symbols; state 0 is the dead one.
struct Dfa
{
    std::vector<std::vector<int>> next;  // kSymbolCount a state
    std::vector<bool> accepts;
    int start = 0;
};

Dfa determinize(const Nfa& nfa, Piece piece)
{
    using Set = std::set<int>;
    const auto close = [&](Set set) {
        std::vector<int> todo(set.begin(), set.end());
        while (!todo.empty())
        {
            const int state = todo.back();
            todo.pop_back();
            for (int other : nfa.states[state].free)
                if (set.insert(other).second)
                    todo.push_back(other);
        }
        return set;
    };
    Dfa dfa;
    std::map<Set, int> known;
    std::vector<Set> sets;
    const auto index = [&](const Set& set) {
        const auto [it, added] = known.emplace(set, int(sets.size()));
        if (added)
        {
            if (sets.size() >= kMaxStates)
                throw std::runtime_error("it is too large");
            sets.push_back(set);
            dfa.accepts.push_back(set.count(piece.out) != 0);
        }
        return it->second;
    };
    index({});
    dfa.start = index(close({piece.in}));
    for (size_t s = 0; s < sets.size(); ++s)
    {
        std::vector<int> row(kSymbolCount, 0);
        const Set from = sets[s];
        for (unsigned symbol = 0; symbol < kSymbolCount; ++symbol)
        {
            Set to;
            for (int state : from)
                if (nfa.states[state].on & bit(symbol))
                    to.insert(nfa.states[state].next);
            if (!to.empty())
                row[symbol] = index(close(to));
        }
        dfa.next.push_back(std::move(row));
    }

    // Moore's minimisation: states that accept the same rests are one. Those no light can end
    // in fall together with state 0, so the kernel drops their paths at once, and one whose
    // diffuse and glossy events lead to the same place needs no split.
    std::vector<int> part(sets.size());
    for (size_t s = 0; s < part.size(); ++s)
        part[s] = dfa.accepts[s] ? 1 : 0;
    for (size_t parts = 0;;)
    {
        std::map<std::vector<int>, int> ids;
        std::vector<int> refined(part.size());
        for (size_t s = 0; s < part.size(); ++s)
        {
            std::vector<int> key = {part[s]};
            for (int to : dfa.next[s])
                key.push_back(part[to]);
            refined[s] = ids.emplace(std::move(key), int(ids.size())).first->second;  // state 0 stays 0
        }
        part = std::move(refined);
        if (ids.size() == parts)
            break;
        parts = ids.size();
    }
    Dfa small;
    small.start = part[dfa.start];
    for (size_t s = 0; s < part.size(); ++s)
        if (size_t(part[s]) == small.next.size())
        {
            small.accepts.push_back(dfa.accepts[s]);
            std::vector<int> row;
            for (int to : dfa.next[s])
                row.push_back(part[to]);
            small.next.push_back(std::move(row));
        }
    return small;
}

}  // namespace

LpeSet compileLpes(const std::vector<std::string>& expressions, const std::vector<std::string>& groups,
                   std::vector<std::string>* errors)
{
    LpeSet set;
    set.next.assign(UCR_LPE_EVENTS, 0);
    set.accept.assign(1, 0);
    for (const std::string& text : expressions)
    {
        uint32_t start = 0;
        try
        {
            Nfa nfa;
            Parser parser(text, groups, &nfa);
            const Piece whole = parser.parse();
            const Dfa dfa = determinize(nfa, whole);
            const int first = dfa.next[dfa.start][kCamera];
            if (first == 0 && !parser.unknownGroup())
                throw std::runtime_error("no path matches it; expressions start with C and end with L or O");
            // State 0 of every expression is the shared one.
            const size_t base = set.accept.size() - 1;
            if (base + dfa.next.size() > 0xffff)
                throw std::runtime_error("the expressions are too large together");
            const auto shared = [base](int state) { return state == 0 ? 0u : uint32_t(base + size_t(state)); };
            for (size_t s = 1; s < dfa.next.size(); ++s)
            {
                for (unsigned event = 0; event < UCR_LPE_EVENTS; ++event)
                    set.next.push_back(uint16_t(shared(dfa.next[s][event])));
                uint32_t accept = dfa.accepts[dfa.next[s][kEmission]] ? UCR_LPE_END_EMISSION : 0u;
                for (unsigned group = 0; group < UCR_LPE_LIGHT_GROUPS; ++group)
                {
                    if (dfa.accepts[dfa.next[s][kLight + group]])
                        accept |= UCR_LPE_END_LIGHT(group);
                    if (dfa.accepts[dfa.next[s][kDome + group]])
                        accept |= UCR_LPE_END_DOME(group);
                }
                set.accept.push_back(accept);
            }
            start = shared(first);
        }
        catch (const std::exception& error)
        {
            if (errors)
                errors->push_back("light path expression " + text + ": " + error.what());
        }
        set.start.push_back(start);
    }
    return set;
}

}  // namespace ucr
