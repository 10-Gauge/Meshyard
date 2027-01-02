using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace Meshyard.Services;

/// <summary>Something with a small picture that can come in later.</summary>
public abstract class Pictured : Observable
{
    ImageSource? _picture;
    public ImageSource? Picture { get => _picture; private set { if (Set(ref _picture, value)) Raise(nameof(NoPicture)); } }
    public Visibility NoPicture => Picture == null ? Visibility.Visible : Visibility.Collapsed;
    public void SetPicture(string url) => Picture = url == "" ? null : new BitmapImage(new Uri(url)) { DecodePixelWidth = 288 };
}

public sealed class AssetItem : Pictured
{
    public long Id { get; init; }
    public string Name { get; init; } = "";
    public string Short { get; init; } = "";
    public string Tag { get; init; } = "";
    public string Record { get; init; } = "";
    public string Maker { get; init; } = "";
    string _role = "";
    /// <summary>Known once the ships' facts have been read (see BrowsePanel.WaitForFacts).</summary>
    public string Role { get => _role; set { if (Set(ref _role, value)) Raise(nameof(Detail)); } }
    public string Group { get; init; } = "";
    public string Category { get; init; } = "";
    public string Subcategory { get; init; } = "";
    public bool Favorite { get; set; }

    /// <summary>The maker's name, above its first ship in the list.</summary>
    public string Header { get; set; } = "";
    public bool UnderMaker { get; set; }
    public Visibility HasHeader => Header == "" ? Visibility.Collapsed : Visibility.Visible;

    public bool IsVehicle => Category is "spaceships" or "groundvehicles";

    // bombs, missiles and torpedoes: the game files them under ships/weapons/missiles
    // ("BOMB_S10_FSKI_Colossus", "MISL_S03_...", "TORP_S10_...")
    public bool IsOrdnance => Category == "scitem" && (Subcategory.Contains("weapons/missiles", StringComparison.OrdinalIgnoreCase)
        || System.Text.RegularExpressions.Regex.IsMatch(Record, "^(bomb|misl|missile|torp|torpedo)_", System.Text.RegularExpressions.RegexOptions.IgnoreCase));

    public string Glyph => Views.BrowsePanel.GlyphOf(Group);
    public string Title => (UnderMaker && Short != "" ? Short : Name) + (Tag == "" ? "" : $" ({Tag})");
    public string Detail => UnderMaker ? Role : Maker == "" ? (Role != "" ? Role : Labels.Category(Category)) : Role == "" ? Maker : $"{Maker} · {Role}";
    public string Line => string.Join(" · ", new[] { Maker, Role }.Where(x => x != "").DefaultIfEmpty(Record));

    public override string ToString() => Title;  // accessible name of its list row

    public static AssetItem From(JsonNode n, Api api)
    {
        var item = new AssetItem
        {
            Id = n.Long("id"),
            Name = n.Str("name"),
            Short = n.Str("short"),
            Tag = n.Str("tag"),
            Record = n.Str("record"),
            Maker = n.Str("maker"),
            Role = n.Str("role"),
            Group = n.Str("group", n.Str("category") == "geometry" ? "files" : ""),
            Category = n.Str("category"),
            Subcategory = n.Str("subcategory"),
            Favorite = n.Bool("favorite"),
        };
        if (n.Str("picture") is { Length: > 0 } url) item.SetPicture(api.Url(url));
        return item;
    }
}

/// <summary>A group in the list on the left: Ships, Armor, Favorites...</summary>
public sealed record ListGroup(string Id, string Title, string Glyph, long N)
{
    public string Count => N < 0 ? "" : $"{N:N0}";
    public override string ToString() => Title;
}

/// <summary>One paint in the strip under the ship: its picture, or its three colors until it has one.</summary>
public sealed class PaintItem : Pictured
{
    public string Id { get; }
    public string Name { get; }
    public Brush ColorA { get; }
    public Brush ColorB { get; }
    public Brush ColorC { get; }

    public PaintItem(JsonNode n, Api api)
    {
        Id = n.Str("id");
        Name = n.Str("name");
        var colors = n.Items("colors").Select(c => Parse(c.GetValue<string>())).ToList();
        var gray = Windows.UI.Color.FromArgb(255, 110, 114, 120);
        ColorA = new SolidColorBrush(colors.ElementAtOrDefault(0) is { A: > 0 } a ? a : gray);
        ColorB = new SolidColorBrush(colors.ElementAtOrDefault(1) is { A: > 0 } b ? b : gray);
        ColorC = new SolidColorBrush(colors.ElementAtOrDefault(2) is { A: > 0 } c2 ? c2 : gray);
        if (n.Str("picture") is { Length: > 0 } url) SetPicture(api.Url(url));
    }

    static Windows.UI.Color Parse(string hex) => Windows.UI.Color.FromArgb(255,
        Convert.ToByte(hex.Substring(1, 2), 16), Convert.ToByte(hex.Substring(3, 2), 16), Convert.ToByte(hex.Substring(5, 2), 16));

    public override string ToString() => Name;
}

/// <summary>A value with a display label, for combo boxes and suggestion lists.</summary>
public sealed record Choice(string Id, string Label)
{
    public override string ToString() => Label;
}

/// <summary>What the inspector, print and export panels work on: an indexed asset or a built figure.</summary>
public sealed class Target
{
    public AssetItem? Asset { get; init; }
    public string? Figure { get; init; }
    public string? FigureUrl { get; init; }
    public string Name { get; init; } = "";
    public string Meta { get; init; } = "";
    public string Description { get; init; } = "";
    public bool IsFigure => Figure != null;

    /// <summary>The fields that identify it in print / analyze / export requests.</summary>
    public void AddTo(JsonObject body)
    {
        if (Figure != null)
        {
            body["figure"] = Figure;
            body["label"] = Name;
        }
        else body["id"] = Asset!.Id;
    }
}

public sealed record Install(string Channel, string Version, string Change, string Path, bool Indexed,
                             string IndexState, string IndexError)
{
    public string Label => $"{Channel} {Version}" + (Indexed ? "" : " (not indexed)");
    public override string ToString() => Label;
}

public static class Labels
{
    public static string Category(string c) => c switch
    {
        "" => "All",
        "spaceships" => "Ships",
        "groundvehicles" => "Vehicles",
        "scitem" => "Items",
        "geometry" => "Geometry files",
        _ => c.Length > 0 ? char.ToUpper(c[0]) + c[1..] : c,
    };
}

/// <summary>State shared by the app's panels, and the events that keep them in step.</summary>
public sealed class AppState(Api api, Jobs jobs, Viewer viewer)
{
    public Api Api { get; } = api;
    public Jobs Jobs { get; } = jobs;
    public Viewer Viewer { get; } = viewer;

    public List<Install> Installs { get; private set; } = [];
    public string? Channel { get; private set; }
    public Install? CurrentInstall => Installs.FirstOrDefault(i => i.Channel == Channel);
    public JsonObject PrintDefaults { get; private set; } = [];
    public List<(string Name, double[] Size)> Printers { get; private set; } = [];
    public List<Choice> ExportFormats { get; private set; } = [];
    public Dictionary<string, string?> Tools { get; private set; } = [];
    public List<string> Searched { get; private set; } = [];
    public bool HaveBlender => Tools.GetValueOrDefault("blender") != null;
    public bool HaveGameTools => Tools.GetValueOrDefault("starbreaker") != null && Tools.GetValueOrDefault("cgf_converter") != null;

    public Target? Selected { get; private set; }

    public event Action? InstallsLoaded;
    public event Action? ChannelChanged;
    public event Action<Target?>? SelectionChanged;

    public async Task LoadInstallsAsync()
    {
        var d = await Api.GetAsync("api/installs");
        Installs = d.Items("installs").Select(i => new Install(
            i.Str("channel"), i.Str("version"), i["change"]?.ToString() ?? "", i.Str("path"), i.Bool("indexed"),
            i["index"].Str("state", "idle"), i["index"].Str("error"))).ToList();
        PrintDefaults = d["print"]?.DeepClone() as JsonObject ?? [];
        Printers = (d["printers"] as JsonArray ?? []).OfType<JsonArray>()
            .Select(x => (x[0]!.GetValue<string>(), x.Skip(1).Select(v => v!.GetValue<double>()).ToArray())).ToList();
        ExportFormats = (d["export_formats"] as JsonArray ?? [])
            .Select(x => new Choice(x![0]!.GetValue<string>(), x[1]!.GetValue<string>())).ToList();
        Tools = (d["tools"] as JsonObject ?? []).ToDictionary(kv => kv.Key, kv => kv.Value?.GetValue<string>());
        Searched = d.Items("searched").Select(s => s.GetValue<string>()).ToList();
        var keep = Channel ?? Prefs.Get("channel");
        var pick = Installs.FirstOrDefault(i => i.Channel == keep)
                   ?? Installs.FirstOrDefault(i => i.Channel == d.Str("default_channel"))
                   ?? Installs.FirstOrDefault();
        var changed = pick?.Channel != Channel;
        Channel = pick?.Channel;
        InstallsLoaded?.Invoke();
        if (changed) ChannelChanged?.Invoke();
    }

    public void SetChannel(string channel)
    {
        if (channel == Channel) return;
        Channel = channel;
        Prefs.Set("channel", channel);
        ChannelChanged?.Invoke();
    }

    public void Select(Target? t)
    {
        Selected = t;
        SelectionChanged?.Invoke(t);
    }
}
