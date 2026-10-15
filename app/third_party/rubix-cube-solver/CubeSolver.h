#ifndef _SOLVER_H_
#define _SOLVER_H_ 1
#pragma once

#include "Cube.h"
#include <algorithm>
#include <string_view>
#include "miscellaneous.h"

using namespace std;

struct CfopSolveResult
{
   vector<string> cross;
   vector<string> f2l;
   vector<string> oll;
   vector<string> pll;
   vector<string> total;
   int totalMoves{0};
   int bestSide{0};
};

class CubeSolver
{
   int bestSide{0}, trials{0}; // TODO initialise in constructor...

private:
   Cube cube;
   vector<string> bestInCubeCross, bestInCubeF2l, bestInCubeOll, bestInCubePll;

public:
   friend istream &operator>>(istream &is, CubeSolver &solver)
   {
      std::cin >> solver.cube;
      return is;
   };
   friend ostream &operator<<(ostream &os, CubeSolver &solver)
   {
      std::cout << solver.cube;
      return os;
   };
   /* ----------------------------------------------------------------------------------------------------------------------------------------
      CONSTRUCTORS FOR Cube CLASS
      ----------------------------------------------------------------------------------------------------------------------------------------*/
   /* ----------------------------------------------------------------------------------------------------------------------------------------
OPERATOR OVERLOADING
----------------------------------------------------------------------------------------------------------------------------------------*/
   // solver &operator=(const solver &source);
   /* ----------------------------------------------------------------------------------------------------------------------------------------
      SETTERS AND GETTERS METHODS
      ----------------------------------------------------------------------------------------------------------------------------------------*/
   void print(int duration);
   int printSolutionSteps(int currentStep);
   int printDirectSteps(const vector<string> &solution, int currentStep);
   vector<string> allInOneSolution();
   bool setFaceletString(const string &facelets, string *error = nullptr);
   void applyDebugFormula(const vector<string> &moves);
   string toFaceletString() const;
   CfopSolveResult getResult();
   // void applySolution();
    void solve();
    void solveFixedSide(int fixedSide);
    void solveForSides(const vector<int> &sides);
    int getSize(const vector<string> &solution);
   int getTotalSolutionSize();
   void Cube_orienter(Cube &src, const int &side);
   void Cube_reorienter(Cube &src, const int &side);
   void algorithmCorrector(const int &side, vector<string> &algorithm);
};

#endif //_SOLVER_H_
