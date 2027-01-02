using System.Text.Json.Nodes;

namespace Meshyard.Services;

/// <summary>One line of a ship's facts. Number is set when more or less of it can be compared.</summary>
public sealed record Fact(string Section, string Label, string Value, double Number = 0);

/// <summary>A ship's facts (shipfacts.py) as lines to show, for the Info tab and side by side.</summary>
public static class Facts
{
    public static List<Fact> Lines(JsonNode? f)
    {
        var rows = new List<Fact>();
        void Add(string section, string label, string value, double n = 0) { if (value != "") rows.Add(new Fact(section, label, value, n)); }
        void Number(string section, string label, double n, string unit, string format = "#,0") { if (n > 0) Add(section, label, n.ToString(format) + unit, n); }

        Add("About", "Career", f.Str("career"));
        Add("About", "Role", f.Str("role"));
        Number("About", "Crew", f.Num("crew"), "");
        if (f?["size"] is JsonArray { Count: 3 } size)
        {
            double At(int i) => size[i]?.GetValue<double>() ?? 0;
            Number("About", "Length", At(1), " m", "0.#");
            Number("About", "Width", At(0), " m", "0.#");
            Number("About", "Height", At(2), " m", "0.#");
        }
        var speed = f?["speed"];
        Number("Flight", "Combat speed", speed.Num("combat"), " m/s");
        Number("Flight", "Boost speed", speed.Num("boost"), " m/s");
        Number("Flight", "Top speed", speed.Num("top"), " m/s");
        var turn = f?["turn"];
        Number("Flight", "Pitch", turn.Num("pitch"), "°/s", "0.#");
        Number("Flight", "Yaw", turn.Num("yaw"), "°/s", "0.#");
        Number("Flight", "Roll", turn.Num("roll"), "°/s", "0.#");
        Number("Flight", "Hydrogen fuel", f?["fuel"].Num("hydrogen") ?? 0, " SCU", "#,0.##");
        Number("Flight", "Quantum fuel", f?["fuel"].Num("quantum") ?? 0, " SCU", "#,0.##");
        foreach (var (section, key) in new[] { ("Weapons", "arms"), ("Components", "parts") })
        {
            if (key == "parts") Number(section, "Shield strength", f.Num("shield"), "");
            foreach (var kind in f.Items(key).GroupBy(p => p.Str("kind")))
                Add(section, kind.Key, string.Join("\n", kind.Select(p =>
                    (p.Long("count") > 1 ? $"{p.Long("count")} × " : "") + p.Str("name") + (p.Long("size") > 0 ? $", size {p.Long("size")}" : ""))));
        }
        return rows;
    }
}

/// <summary>One item that differs between two builds of the game.</summary>
public sealed class BuildRow
{
    public string Record { get; init; } = "";
    public string Name { get; init; } = "";
    public string Group { get; init; } = "";
    public List<(string Label, string Old, string New)> Changes { get; init; } = [];
    public string Kind { get; init; } = "";
    public string Summary => Group + " · " + (Kind != "changed" ? Record
        : Changes.Count == 0 ? "Other values changed" : string.Join(", ", Changes.Select(c => c.Label)));
    public override string ToString() => Name;

    public static BuildRow From(JsonNode n, string kind, JsonNode? titles) => new()
    {
        Record = n.Str("record"),
        Name = n.Str("name") + (n.Str("tag") is { Length: > 0 } t ? $" ({t})" : ""),
        Group = titles.Str(n.Str("group"), n.Str("group")),
        Kind = kind,
        Changes = n.Items("changes").Select(c => (c.Str("label"), c.Str("old"), c.Str("new"))).ToList(),
    };
}
