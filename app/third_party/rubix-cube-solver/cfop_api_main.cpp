#include <chrono>
#include <cctype>
#include <exception>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "CubeSolver.h"

using namespace std;

static string jsonEscape(const string &value)
{
    string out;
    for (char ch : value)
    {
        switch (ch)
        {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out += ch;
            break;
        }
    }
    return out;
}

static string normaliseMove(const string &move)
{
    if (move.size() > 1 && move.back() == 'P')
        return move.substr(0, move.size() - 1) + "'";
    return move;
}

static string moveBase(const string &move)
{
    string normalized = normaliseMove(move);
    if (normalized.size() >= 2 && normalized[1] == 'w')
        return normalized.substr(0, 2);
    return normalized.substr(0, 1);
}

static string moveSuffix(const string &move)
{
    string normalized = normaliseMove(move);
    string base = moveBase(normalized);
    if (normalized.size() <= base.size())
        return "";
    return normalized.substr(base.size());
}

static string absoluteTokenForRelative(const string &relativeMove, const map<char, char> &absoluteToRelative)
{
    string normalized = normaliseMove(relativeMove);
    if (normalized.empty())
        return "";

    string base = moveBase(normalized);
    string suffix = moveSuffix(normalized);
    char relFace = static_cast<char>(toupper(base[0]));

    for (const auto &entry : absoluteToRelative)
    {
        if (entry.second == relFace)
        {
            string absoluteBase(1, entry.first);
            if (base.size() == 2 && base[1] == 'w')
                absoluteBase += "w";
            if (islower(static_cast<unsigned char>(base[0])))
                absoluteBase[0] = static_cast<char>(tolower(absoluteBase[0]));
            return absoluteBase + suffix;
        }
    }

    return normalized;
}

static void updateOrientationForRotation(const string &move, map<char, char> &absoluteToRelative)
{
    string normalized = normaliseMove(move);
    if (normalized.empty())
        return;

    char axis = normalized[0];
    if (axis != 'x' && axis != 'y' && axis != 'z')
        return;

    int times = 1;
    if (normalized.find('2') != string::npos)
        times = 2;
    else if (normalized.find('\'') != string::npos)
        times = 3;

    auto rotateOnce = [&]() {
        map<char, char> previous = absoluteToRelative;
        for (const auto &entry : previous)
        {
            char rel = entry.second;
            char next = rel;
            if (axis == 'x')
            {
                if (rel == 'U')
                    next = 'B';
                else if (rel == 'B')
                    next = 'D';
                else if (rel == 'D')
                    next = 'F';
                else if (rel == 'F')
                    next = 'U';
            }
            else if (axis == 'y')
            {
                if (rel == 'F')
                    next = 'L';
                else if (rel == 'L')
                    next = 'B';
                else if (rel == 'B')
                    next = 'R';
                else if (rel == 'R')
                    next = 'F';
            }
            else if (axis == 'z')
            {
                if (rel == 'U')
                    next = 'R';
                else if (rel == 'R')
                    next = 'D';
                else if (rel == 'D')
                    next = 'L';
                else if (rel == 'L')
                    next = 'U';
            }
            absoluteToRelative[entry.first] = next;
        }
    };

    for (int i = 0; i < times; i++)
        rotateOnce();
}

static map<char, char> initialAbsoluteToRelative()
{
    return {
        {'U', 'U'},
        {'D', 'D'},
        {'F', 'F'},
        {'B', 'B'},
        {'L', 'L'},
        {'R', 'R'},
    };
}

static vector<string> relativeToAbsoluteMoves(const vector<string> &moves, map<char, char> &absoluteToRelative)
{
    vector<string> absoluteMoves;
    absoluteMoves.reserve(moves.size());

    for (const string &move : moves)
    {
        string normalized = normaliseMove(move);
        if (normalized.empty())
            continue;

        char base = normalized[0];
        if (base == 'x' || base == 'y' || base == 'z')
        {
            updateOrientationForRotation(normalized, absoluteToRelative);
            absoluteMoves.push_back(normalized);
            continue;
        }

        absoluteMoves.push_back(absoluteTokenForRelative(normalized, absoluteToRelative));
    }

    return absoluteMoves;
}

static string joinMoves(const vector<string> &moves)
{
    string out;
    for (const string &move : moves)
    {
        if (move.empty())
            continue;
        if (!out.empty())
            out += " ";
        out += normaliseMove(move);
    }
    return out;
}

static void printMoveArray(const vector<string> &moves)
{
    cout << "[";
    bool first = true;
    for (const string &move : moves)
    {
        if (move.empty())
            continue;
        if (!first)
            cout << ",";
        cout << "\"" << jsonEscape(normaliseMove(move)) << "\"";
        first = false;
    }
    cout << "]";
}

static void printSegment(const string &phase, const vector<string> &moves)
{
    cout << "{\"phase\":\"" << phase << "\",";
    cout << "\"moveCount\":" << moves.size() << ",";
    cout << "\"formula\":\"" << jsonEscape(joinMoves(moves)) << "\",";
    cout << "\"moves\":";
    printMoveArray(moves);
    cout << "}";
}

static string baseColorForBestSide(int side)
{
    switch (side)
    {
    case 0:
        return "green";
    case 1:
        return "blue";
    case 2:
        return "orange";
    case 3:
        return "red";
    case 4:
        return "white";
    case 5:
    default:
        return "yellow";
    }
}

static string lowerString(string value)
{
    for (char &ch : value)
        ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));
    return value;
}

static int sideForBaseColor(const string &baseColor)
{
    string color = lowerString(baseColor);
    if (color == "green")
        return 0;
    if (color == "blue")
        return 1;
    if (color == "orange")
        return 2;
    if (color == "red")
        return 3;
    if (color == "white")
        return 4;
    if (color == "yellow")
        return 5;
    return -1;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && string(argv[1]) == "--dump-after")
    {
        CubeSolver dumpSolver;
        string error;
        dumpSolver.setFaceletString("fffffffffrrrrrrrrruuuuuuuuudddddddddlllllllllbbbbbbbbb", &error);
        vector<string> moves;
        for (int i = 2; i < argc; i++)
            moves.push_back(argv[i]);
        dumpSolver.applyDebugFormula(moves);
        cout << dumpSolver.toFaceletString() << endl;
        return 0;
    }

    string state;
    if (argc >= 2)
    {
        state = argv[1];
    }
    else
    {
        cin >> state;
    }

    int fixedSide = -1;
    if (argc >= 3)
    {
        fixedSide = sideForBaseColor(argv[2]);
        if (fixedSide < 0)
        {
            cout << "{\"ok\":false,\"source\":\"native-cfop\",\"error\":\"invalid base color: "
                 << jsonEscape(argv[2]) << "\"}" << endl;
            return 2;
        }
    }

    CubeSolver solver;
    string error;
    if (!solver.setFaceletString(state, &error))
    {
        cout << "{\"ok\":false,\"source\":\"native-cfop\",\"error\":\"" << jsonEscape(error) << "\"}" << endl;
        return 2;
    }

    auto start = chrono::high_resolution_clock::now();
    ostringstream solverLog;
    streambuf *oldCout = cout.rdbuf(solverLog.rdbuf());
    try
    {
        if (fixedSide >= 0)
            solver.solveFixedSide(fixedSide);
        else
            solver.solve();
    }
    catch (const exception &ex)
    {
        cout.rdbuf(oldCout);
        cout << "{\"ok\":false,\"source\":\"native-cfop\",\"error\":\""
             << jsonEscape(ex.what()) << "\"}" << endl;
        return 3;
    }
    catch (...)
    {
        cout.rdbuf(oldCout);
        cout << "{\"ok\":false,\"source\":\"native-cfop\",\"error\":\"unknown native solver exception\"}" << endl;
        return 3;
    }
    cout.rdbuf(oldCout);
    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end - start).count();

    CfopSolveResult result = solver.getResult();
    string solveBaseColor = baseColorForBestSide(result.bestSide);
    map<char, char> absoluteToRelative = initialAbsoluteToRelative();
    vector<string> absoluteCross = relativeToAbsoluteMoves(result.cross, absoluteToRelative);
    vector<string> absoluteF2l = relativeToAbsoluteMoves(result.f2l, absoluteToRelative);
    vector<string> absoluteOll = relativeToAbsoluteMoves(result.oll, absoluteToRelative);
    vector<string> absolutePll = relativeToAbsoluteMoves(result.pll, absoluteToRelative);
    vector<string> absoluteTotal;
    absoluteTotal.insert(absoluteTotal.end(), absoluteCross.begin(), absoluteCross.end());
    absoluteTotal.insert(absoluteTotal.end(), absoluteF2l.begin(), absoluteF2l.end());
    absoluteTotal.insert(absoluteTotal.end(), absoluteOll.begin(), absoluteOll.end());
    absoluteTotal.insert(absoluteTotal.end(), absolutePll.begin(), absolutePll.end());

    cout << "{\"ok\":true,";
    cout << "\"source\":\"native-cfop\",";
    cout << "\"durationMs\":" << duration << ",";
    cout << "\"bestSide\":" << result.bestSide << ",";
    cout << "\"baseColor\":\"" << solveBaseColor << "\",";
    cout << "\"formula\":\"" << jsonEscape(joinMoves(absoluteTotal)) << "\",";
    cout << "\"moveCount\":" << result.totalMoves << ",";
    cout << "\"formulaMode\":\"absolute-color-bound\",";
    cout << "\"colorBinding\":{\"R\":\"red\",\"L\":\"orange\",\"U\":\"white\",\"D\":\"yellow\",\"F\":\"green\",\"B\":\"blue\"},";
    cout << "\"phaseSegments\":[";
    printSegment("C", absoluteCross);
    cout << ",";
    printSegment("F", absoluteF2l);
    cout << ",";
    printSegment("O", absoluteOll);
    cout << ",";
    printSegment("P", absolutePll);
    cout << "],";
    cout << "\"relativeFormula\":\"" << jsonEscape(joinMoves(result.total)) << "\",";
    cout << "\"candidates\":[{\"source\":\"native-cfop\",\"formula\":\"" << jsonEscape(joinMoves(absoluteTotal)) << "\",\"moveCount\":" << result.totalMoves << ",\"formulaMode\":\"absolute-color-bound\",\"baseColor\":\"" << solveBaseColor << "\"}]";
    cout << "}" << endl;
    return 0;
}
