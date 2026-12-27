////////////////////////////////////////////////////////////
/// @file BivariateBicycleCode.cpp
/// @brief Construction of bivariate bicycle codes, their logical operators and their encoding.
///
/// Implements the presets, the text form of the parameters, the check matrices, the search, pairing and validation
/// of logical operators, and the encoding class that prepares logical states.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BivariateBicycleCode.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Pauli.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Preset codes; the [[18, 4, 4]] code is from Wang et al. 2025 (arXiv:2505.09684), the others are from Bravyi et
/// al. 2024.
///
/// The terms keep the order of the tables in these papers.
////////////////////////////////////////////////////////////
static const std::array<BivariateBicycleParameters, 6> BIVARIATE_BICYCLE_PRESETS = {{
    {3, 3, {{{1, 0}, {0, 0}, {0, 2}}}, {{{0, 1}, {0, 0}, {2, 0}}}, 4},  // [[18, 4, 4]]
    {6, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 6},  // [[72, 12, 6]]
    {15, 3, {{{9, 0}, {0, 1}, {0, 2}}}, {{{0, 0}, {2, 0}, {7, 0}}}, 10},  // [[90, 8, 10]]
    {9, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 10},  // [[108, 8, 10]]
    {12, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 12},  // [[144, 12, 12]]
    {12, 12, {{{3, 0}, {0, 2}, {0, 7}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 18},  // [[288, 12, 18]]
}};

////////////////////////////////////////////////////////////
/// @brief Term of A (0 to 2) or B (3 to 5) through which the X checks act in each of their six CNOT layers.
///
/// Follows the syndrome round of Bravyi et al. 2024, in which X checks start one layer after the Z checks. Together
/// with Z_CHECK_CNOT_ORDER it uses each data qubit at most once per layer and keeps the check qubits unentangled with
/// each other; most other orders do not.
////////////////////////////////////////////////////////////
static constexpr std::array<std::size_t, 6> X_CHECK_CNOT_ORDER = {1, 4, 3, 5, 0, 2};

////////////////////////////////////////////////////////////
/// @brief Term of B (0 to 2) or A (3 to 5) through which the Z checks act in each of their six CNOT layers.
////////////////////////////////////////////////////////////
static constexpr std::array<std::size_t, 6> Z_CHECK_CNOT_ORDER = {3, 5, 0, 1, 2, 4};

////////////////////////////////////////////////////////////
/// @brief Converts a size to an Eigen index.
///
/// @param value Matrix dimension or index.
/// @return The same value as Eigen::Index.
////////////////////////////////////////////////////////////
static Eigen::Index ToIndex(const std::size_t value) {
  return static_cast<Eigen::Index>(value);
}

////////////////////////////////////////////////////////////
/// @brief Reads one term of a polynomial.
///
/// @param text Term without whitespace.
/// @param l Order of x.
/// @param m Order of y.
/// @return Term with reduced exponents.
/// @throws std::invalid_argument If the text is not `1`, `x<i>`, `y<j>` or `x<i>y<j>`.
////////////////////////////////////////////////////////////
static BivariateBicycleTerm ParseTerm(const std::string& text, const std::size_t l, const std::size_t m) {
  if (text == "1") {
    return {};
  }
  BivariateBicycleTerm term;
  std::size_t position = 0;
  const auto ReadPower = [&](const char variable, const std::size_t order) -> std::size_t {
    if ((position >= text.size()) || (text[position] != variable)) {
      return 0;
    }
    const std::size_t begin = ++position;
    while ((position < text.size()) && (text[position] >= '0') && (text[position] <= '9')) {
      ++position;
    }
    const std::size_t exponent =
        ((position == begin) ? 1 : ParseSize(text.substr(begin, position - begin), "ParseTerm exponent"));
    return exponent % order;
  };
  term.xExponent = ReadPower('x', l);
  term.yExponent = ReadPower('y', m);
  if (text.empty() || (position != text.size())) {
    throw std::invalid_argument("ParseTerm: expected a term 1, x<i>, y<j> or x<i>y<j>, got '" + text + "'.");
  }
  return term;
}

////////////////////////////////////////////////////////////
/// @brief Reads a polynomial with three terms.
///
/// @param text Terms joined by '+', without whitespace.
/// @param l Order of x.
/// @param m Order of y.
/// @return Terms in the order of the text.
/// @throws std::invalid_argument If the text does not hold three valid terms.
////////////////////////////////////////////////////////////
static std::array<BivariateBicycleTerm, 3> ParsePolynomial(
    const std::string& text,
    const std::size_t l,
    const std::size_t m) {
  const std::vector<std::string> terms = SplitStringEveryDelimiter(text, '+');
  if (terms.size() != 3) {
    throw std::invalid_argument("ParsePolynomial: a polynomial needs three terms, got '" + text + "'.");
  }
  return {ParseTerm(terms[0], l, m), ParseTerm(terms[1], l, m), ParseTerm(terms[2], l, m)};
}

////////////////////////////////////////////////////////////
/// @brief Writes a polynomial with explicit exponents.
///
/// @param terms Terms of the polynomial.
/// @return Terms joined by '+', in their order.
////////////////////////////////////////////////////////////
static std::string FormatPolynomial(const std::array<BivariateBicycleTerm, 3>& terms) {
  std::string text;
  for (const BivariateBicycleTerm& term : terms) {
    if (!text.empty()) {
      text += '+';
    }
    if (term == BivariateBicycleTerm{}) {
      text += '1';
      continue;
    }
    if (term.xExponent > 0) {
      text += "x" + std::to_string(term.xExponent);
    }
    if (term.yExponent > 0) {
      text += "y" + std::to_string(term.yExponent);
    }
  }
  return text;
}

////////////////////////////////////////////////////////////
/// @brief Returns the row indices of a matrix in order of increasing weight of the row; rows of equal weight keep their order.
///
/// @param matrix Binary matrix.
/// @return Sorted row indices.
////////////////////////////////////////////////////////////
static std::vector<std::size_t> RowsByWeight(const Mod2Matrix& matrix) {
  const Eigen::VectorXi weights = matrix.cast<int>().rowwise().sum();
  std::vector<std::size_t> rows(static_cast<std::size_t>(matrix.rows()));
  std::iota(rows.begin(), rows.end(), std::size_t{0});
  std::stable_sort(rows.begin(), rows.end(), [&weights](const std::size_t left, const std::size_t right) {
    return weights(ToIndex(left)) < weights(ToIndex(right));
  });
  return rows;
}

////////////////////////////////////////////////////////////
/// @brief Copies chosen rows of a matrix.
///
/// @param matrix Matrix to copy from.
/// @param rows Row indices.
/// @return Matrix holding the chosen rows in the given order.
////////////////////////////////////////////////////////////
static Mod2Matrix SelectRows(const Mod2Matrix& matrix, const std::vector<std::size_t>& rows) {
  Mod2Matrix selected(ToIndex(rows.size()), matrix.cols());
  for (std::size_t index = 0; index < rows.size(); ++index) {
    selected.row(ToIndex(index)) = matrix.row(ToIndex(rows[index]));
  }
  return selected;
}

////////////////////////////////////////////////////////////
/// @brief Splits encoding arguments into code parameters and round count.
///
/// @param encodingArgs Preset name or `l|m|A|B|d`, optionally followed by `|r`.
/// @return Code parameters and round count, which is the distance when omitted.
/// @throws std::invalid_argument If the parameters or the round count are malformed.
/// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
////////////////////////////////////////////////////////////
static std::pair<BivariateBicycleParameters, std::size_t> ParseEncodingArguments(const std::string& encodingArgs) {
  const std::size_t fieldCount = SplitStringEveryDelimiter(encodingArgs, '|').size();
  if ((fieldCount != 1) && (fieldCount != 2) && (fieldCount != 5) && (fieldCount != 6)) {
    throw std::invalid_argument(
        "BivariateBicycleCode: expected a preset or l|m|A|B|d, optionally followed by |r, got '" + encodingArgs + "'");
  }
  if ((fieldCount == 1) || (fieldCount == 5)) {
    const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(encodingArgs);
    return {parameters, parameters.distance};
  }
  const std::size_t delimiter = encodingArgs.rfind('|');
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(encodingArgs.substr(0, delimiter));
  const std::size_t rounds =
      ParsePositiveSize(RemoveWhitespace(encodingArgs.substr(delimiter + 1)), "BivariateBicycleCode rounds");
  return {parameters, rounds};
}

////////////////////////////////////////////////////////////
/// @brief Lists the data qubits on which a physical operator acts.
///
/// @param operators Matrix with one operator per row and one column per data qubit.
/// @param row Row of the operator.
/// @param blockSize Number l m of X check qubits, whose indices come before those of the data qubits.
/// @return Physical coordinates in increasing order.
////////////////////////////////////////////////////////////
static std::vector<QubitCoordinates> GetOperatorSupport(
    const Mod2Matrix& operators,
    const std::size_t row,
    const std::size_t blockSize) {
  std::vector<QubitCoordinates> support;
  for (Eigen::Index column = 0; column < operators.cols(); ++column) {
    if (operators(ToIndex(row), column) != 0) {
      support.push_back(
          {CheckedIntegerCast<std::uint16_t>(
               blockSize + static_cast<std::size_t>(column), "BivariateBicycleCode data qubit index"),
           0});
    }
  }
  return support;
}

////////////////////////////////////////////////////////////
/// @brief Places gates in the earliest layers that keep the order of gates on every qubit.
///
/// @param gates Gate labels and targets in execution order.
/// @return Circuit in which no qubit is used twice in a layer.
////////////////////////////////////////////////////////////
static CircuitLayout ScheduleGates(const std::vector<std::pair<std::string, std::vector<QubitCoordinates>>>& gates) {
  CircuitLayout circuit;
  std::map<QubitCoordinates, std::size_t> nextFreeLayer;
  for (const auto& [label, qubits] : gates) {
    std::size_t layer = 0;
    for (const QubitCoordinates& qubit : qubits) {
      layer = std::max(layer, nextFreeLayer[qubit]);
    }
    if (layer >= circuit.size()) {
      circuit.resize(layer + 1);
    }
    for (const QubitCoordinates& qubit : qubits) {
      circuit[layer][label].push_back(qubit);
      nextFreeLayer[qubit] = layer + 1;
    }
  }
  return circuit;
}

BivariateBicycleParameters ParseBivariateBicycleParameters(const std::string& text) {
  const std::vector<std::string> fields = SplitStringEveryDelimiter(RemoveWhitespace(text), '|');
  if (fields.size() == 1) {
    const std::size_t dataQubitCount = ParsePositiveSize(fields[0], "ParseBivariateBicycleParameters preset");
    for (const BivariateBicycleParameters& preset : BIVARIATE_BICYCLE_PRESETS) {
      if (2 * preset.l * preset.m == dataQubitCount) {
        return preset;
      }
    }
    throw std::invalid_argument("ParseBivariateBicycleParameters: no preset has " + fields[0] + " data qubits.");
  }
  if (fields.size() != 5) {
    throw std::invalid_argument("ParseBivariateBicycleParameters: expected a preset or l|m|A|B|d, got '" + text + "'.");
  }
  BivariateBicycleParameters parameters;
  parameters.l = ParsePositiveSize(fields[0], "ParseBivariateBicycleParameters l");
  parameters.m = ParsePositiveSize(fields[1], "ParseBivariateBicycleParameters m");
  parameters.aTerms = ParsePolynomial(fields[2], parameters.l, parameters.m);
  parameters.bTerms = ParsePolynomial(fields[3], parameters.l, parameters.m);
  parameters.distance = ParsePositiveSize(fields[4], "ParseBivariateBicycleParameters distance");
  ValidateBivariateBicycleParameters(parameters);
  return parameters;
}

std::string FormatBivariateBicycleParameters(const BivariateBicycleParameters& parameters) {
  for (const BivariateBicycleParameters& preset : BIVARIATE_BICYCLE_PRESETS) {
    if (parameters == preset) {
      return std::to_string(2 * preset.l * preset.m);
    }
  }
  return std::to_string(parameters.l) + "|" + std::to_string(parameters.m) + "|" + FormatPolynomial(parameters.aTerms) +
      "|" + FormatPolynomial(parameters.bTerms) + "|" + std::to_string(parameters.distance);
}

void ValidateBivariateBicycleParameters(const BivariateBicycleParameters& parameters) {
  if ((parameters.l == 0) || (parameters.m == 0) || (parameters.distance == 0)) {
    throw std::invalid_argument("ValidateBivariateBicycleParameters: l, m and the distance must be positive");
  }
  // The division avoids overflow of l * m.
  if (parameters.l > BIVARIATE_BICYCLE_MAX_BLOCK_SIZE / parameters.m) {
    throw std::overflow_error(
        "ValidateBivariateBicycleParameters: l * m exceeds " + std::to_string(BIVARIATE_BICYCLE_MAX_BLOCK_SIZE));
  }
  for (const std::array<BivariateBicycleTerm, 3>& terms : {parameters.aTerms, parameters.bTerms}) {
    for (const BivariateBicycleTerm& term : terms) {
      if ((term.xExponent >= parameters.l) || (term.yExponent >= parameters.m)) {
        throw std::invalid_argument("ValidateBivariateBicycleParameters: an exponent is not reduced modulo l or m");
      }
    }
    if ((terms[0] == terms[1]) || (terms[0] == terms[2]) || (terms[1] == terms[2])) {
      throw std::invalid_argument(
          "ValidateBivariateBicycleParameters: the terms of " + FormatPolynomial(terms) + " are not distinct");
    }
  }
}

Mod2Matrix BuildBivariateBicyclePolynomialMatrix(
    const Mod2Vector& polynomial,
    const std::size_t l,
    const std::size_t m) {
  if (polynomial.size() != ToIndex(l * m)) {
    throw std::invalid_argument("BuildBivariateBicyclePolynomialMatrix: the polynomial does not have length l * m");
  }
  Mod2Matrix matrix = Mod2Matrix::Zero(ToIndex(l * m), ToIndex(l * m));
  for (std::size_t index = 0; index < l * m; ++index) {
    if (polynomial(ToIndex(index)) == 0) {
      continue;
    }
    for (std::size_t row = 0; row < l * m; ++row) {
      const std::size_t xExponent = (row / m + index / m) % l;
      const std::size_t yExponent = (row % m + index % m) % m;
      matrix(ToIndex(row), ToIndex(xExponent * m + yExponent)) = 1;
    }
  }
  return matrix;
}

BivariateBicycleCheckMatrices BuildBivariateBicycleCheckMatrices(const BivariateBicycleParameters& parameters) {
  ValidateBivariateBicycleParameters(parameters);
  const std::size_t l = parameters.l;
  const std::size_t m = parameters.m;
  const std::size_t blockSize = l * m;

  BivariateBicycleCheckMatrices checks;
  const auto BuildBlock = [&](const std::array<BivariateBicycleTerm, 3>& terms,
                              std::array<std::vector<std::size_t>, 3>& neighbors) {
    Mod2Matrix block = Mod2Matrix::Zero(ToIndex(blockSize), ToIndex(blockSize));
    for (std::size_t term = 0; term < terms.size(); ++term) {
      neighbors[term].resize(blockSize);
      for (std::size_t row = 0; row < blockSize; ++row) {
        const std::size_t column = ((row / m + terms[term].xExponent) % l) * m + (row % m + terms[term].yExponent) % m;
        neighbors[term][row] = column;
        block(ToIndex(row), ToIndex(column)) = 1;
      }
    }
    return block;
  };
  const Mod2Matrix a = BuildBlock(parameters.aTerms, checks.aNeighbors);
  const Mod2Matrix b = BuildBlock(parameters.bTerms, checks.bNeighbors);
  checks.hx = Mod2HStack(a, b);
  checks.hz = Mod2HStack(b.transpose(), a.transpose());

  if (!Mod2Multiply(checks.hx, checks.hz.transpose()).isZero()) {
    throw std::runtime_error("BuildBivariateBicycleCheckMatrices: the X and Z checks do not commute");
  }
  checks.logicalQubitCount = 2 * blockSize - Mod2Rank(checks.hx) - Mod2Rank(checks.hz);
  if (checks.logicalQubitCount == 0) {
    throw std::invalid_argument(
        "BuildBivariateBicycleCheckMatrices: BivariateBicycleCode(" + FormatBivariateBicycleParameters(parameters) +
        ") has no logical qubit");
  }
  return checks;
}

BivariateBicycleLogicalPolynomials FindBivariateBicycleLogicalPolynomials(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks) {
  const std::size_t l = parameters.l;
  const std::size_t m = parameters.m;
  const Eigen::Index blockSize = ToIndex(l * m);

  // Hz = [B^T | A^T], so its left half and all of it have the two kernels as right kernels.
  const Mod2Matrix fCandidates = Mod2Nullspace(checks.hz.leftCols(blockSize));  // Bf = 0
  const Mod2Matrix ghCandidates = Mod2Nullspace(checks.hz);  // gB + hA = 0
  const std::vector<std::size_t> ghRows = RowsByWeight(ghCandidates);

  for (const std::size_t fRow : RowsByWeight(fCandidates)) {
    const Mod2Vector f = fCandidates.row(ToIndex(fRow)).transpose();
    const Mod2Matrix fMatrix = BuildBivariateBicyclePolynomialMatrix(f, l, m);
    for (const std::size_t ghRow : ghRows) {
      const Mod2Vector h = ghCandidates.row(ToIndex(ghRow)).tail(blockSize).transpose();
      if (h.isZero()) {
        continue;
      }
      const Mod2Matrix product = Mod2Multiply(fMatrix, BuildBivariateBicyclePolynomialMatrix(h, l, m));
      if (2 * Mod2Rank(product) == checks.logicalQubitCount) {
        return {f, ghCandidates.row(ToIndex(ghRow)).head(blockSize).transpose(), h};
      }
    }
  }
  throw std::runtime_error(
      "FindBivariateBicycleLogicalPolynomials: no polynomials f, g, h reach all " +
      std::to_string(checks.logicalQubitCount) + " logical qubits of BivariateBicycleCode(" +
      FormatBivariateBicycleParameters(parameters) + ")");
}

BivariateBicycleOperatorFamilies BuildBivariateBicycleOperatorFamilies(
    const BivariateBicycleLogicalPolynomials& polynomials,
    const std::size_t l,
    const std::size_t m) {
  const Mod2Matrix f = BuildBivariateBicyclePolynomialMatrix(polynomials.f, l, m);
  const Mod2Matrix g = BuildBivariateBicyclePolynomialMatrix(polynomials.g, l, m);
  const Mod2Matrix h = BuildBivariateBicyclePolynomialMatrix(polynomials.h, l, m);
  const Mod2Matrix zero = Mod2Matrix::Zero(f.rows(), f.cols());
  return {
      Mod2HStack(f, zero),
      Mod2HStack(g, h),
      Mod2HStack(h.transpose(), g.transpose()),
      Mod2HStack(zero, f.transpose()),
      Mod2Multiply(f, h)};
}

std::optional<BivariateBicyclePairing> PairBivariateBicycleOperatorsGreedily(
    const Mod2Matrix& commutation,
    const std::size_t pairCount,
    const std::size_t attempts) {
  std::mt19937_64 engine(BIVARIATE_BICYCLE_PAIRING_SEED);
  std::vector<std::size_t> rowOrder(static_cast<std::size_t>(commutation.rows()));
  for (std::size_t attempt = 0; attempt < attempts; ++attempt) {
    std::iota(rowOrder.begin(), rowOrder.end(), std::size_t{0});
    ShuffleInPlace(rowOrder, engine);

    BivariateBicyclePairing pairing;
    for (const std::size_t row : rowOrder) {
      if (pairing.xRows.size() == pairCount) {
        break;
      }
      const auto Anticommutes = [&commutation](const std::size_t xRow, const std::size_t zRow) {
        return commutation(ToIndex(xRow), ToIndex(zRow)) != 0;
      };
      if (std::ranges::any_of(pairing.zRows, [&](const std::size_t zRow) { return Anticommutes(row, zRow); })) {
        continue;
      }
      std::vector<std::size_t> partners;
      for (std::size_t zRow = 0; zRow < static_cast<std::size_t>(commutation.cols()); ++zRow) {
        if (Anticommutes(row, zRow) &&
            std::ranges::none_of(pairing.xRows, [&](const std::size_t xRow) { return Anticommutes(xRow, zRow); })) {
          partners.push_back(zRow);
        }
      }
      if (!partners.empty()) {
        pairing.xRows.push_back(row);
        pairing.zRows.push_back(partners[DrawIndex(engine, partners.size())]);
      }
    }
    if (pairing.xRows.size() == pairCount) {
      pairing.zCombination = Mod2Identity(pairCount);
      return pairing;
    }
  }
  return std::nullopt;
}

BivariateBicyclePairing PairBivariateBicycleOperatorsByInversion(
    const Mod2Matrix& commutation,
    const std::size_t pairCount) {
  BivariateBicyclePairing pairing;
  pairing.xRows = Mod2PivotRows(commutation);
  if (pairing.xRows.size() < pairCount) {
    throw std::invalid_argument(
        "PairBivariateBicycleOperatorsByInversion: the commutation matrix has rank " +
        std::to_string(pairing.xRows.size()) + ", below the " + std::to_string(pairCount) + " pairs requested");
  }
  pairing.xRows.resize(pairCount);
  const Mod2Matrix chosenColumns = SelectRows(commutation, pairing.xRows).transpose();
  pairing.zRows = Mod2PivotRows(chosenColumns);
  // The selected rows of the transpose form W^T, and (W^T)^-1 = (W^-1)^T.
  pairing.zCombination = Mod2Inverse(SelectRows(chosenColumns, pairing.zRows));
  return pairing;
}

BivariateBicycleLogicalBasis AssembleBivariateBicycleLogicalBasis(
    const BivariateBicycleOperatorFamilies& families,
    const BivariateBicyclePairing& pairing) {
  return {
      Mod2VStack(SelectRows(families.xUnprimed, pairing.xRows), SelectRows(families.xPrimed, pairing.xRows)),
      Mod2VStack(
          Mod2Multiply(pairing.zCombination, SelectRows(families.zUnprimed, pairing.zRows)),
          Mod2Multiply(pairing.zCombination, SelectRows(families.zPrimed, pairing.zRows)))};
}

void ValidateBivariateBicycleLogicalBasis(
    const BivariateBicycleCheckMatrices& checks,
    const BivariateBicycleLogicalBasis& basis) {
  const auto Require = [](const bool condition, const std::string& failure) {
    if (!condition) {
      throw std::runtime_error("ValidateBivariateBicycleLogicalBasis: " + failure);
    }
  };
  const std::size_t k = checks.logicalQubitCount;
  for (const Mod2Matrix& operators : {basis.logicalX, basis.logicalZ}) {
    Require(
        (operators.rows() == ToIndex(k)) && (operators.cols() == checks.hx.cols()),
        "a logical operator matrix does not have one row per logical qubit and one column per data qubit");
  }
  Require(
      Mod2Multiply(checks.hz, basis.logicalX.transpose()).isZero(), "a logical X operator anticommutes with a Z check");
  Require(
      Mod2Multiply(checks.hx, basis.logicalZ.transpose()).isZero(),
      "a logical Z operator anticommutes with an X check");
  Require(
      Mod2Multiply(basis.logicalX, basis.logicalZ.transpose()) == Mod2Identity(k),
      "the logical X and Z operators are not dual");
  Require(
      Mod2Rank(Mod2VStack(checks.hx, basis.logicalX)) == Mod2Rank(checks.hx) + k,
      "the logical X operators are not independent of the X checks and each other");
  Require(
      Mod2Rank(Mod2VStack(checks.hz, basis.logicalZ)) == Mod2Rank(checks.hz) + k,
      "the logical Z operators are not independent of the Z checks and each other");
}

BivariateBicycleLogicalBasis BuildBivariateBicycleLogicalBasis(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks) {
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const std::size_t pairCount = checks.logicalQubitCount / 2;
  std::optional<BivariateBicyclePairing> pairing =
      PairBivariateBicycleOperatorsGreedily(families.commutation, pairCount);
  if (!pairing.has_value()) {
    pairing = PairBivariateBicycleOperatorsByInversion(families.commutation, pairCount);
  }
  BivariateBicycleLogicalBasis basis = AssembleBivariateBicycleLogicalBasis(families, *pairing);
  ValidateBivariateBicycleLogicalBasis(checks, basis);
  return basis;
}

std::uint64_t HashBivariateBicycleLogicalBasis(const BivariateBicycleLogicalBasis& basis) {
  std::uint64_t hash = FNV1A_64_OFFSET_BASIS;
  for (const Mod2Matrix* operators : {&basis.logicalX, &basis.logicalZ}) {
    hash = HashFnv1a64Word(static_cast<std::uint64_t>(operators->rows()), hash);
    hash = HashFnv1a64Word(static_cast<std::uint64_t>(operators->cols()), hash);
    for (Eigen::Index row = 0; row < operators->rows(); ++row) {
      for (Eigen::Index column = 0; column < operators->cols(); ++column) {
        hash = HashFnv1a64Word((*operators)(row, column), hash);
      }
    }
  }
  return hash;
}

BivariateBicycleCode::BivariateBicycleCode(const std::string& encodingArgs)
    : ErrorCorrectionCodeBase(
          ConstructParameterizedIdentifier("BivariateBicycleCode", NormalizeArgumentFormat(encodingArgs))) {
  std::tie(parameters, configuredRounds) = ParseEncodingArguments(encodingArgs);
  checks = BuildBivariateBicycleCheckMatrices(parameters);
  logicalBasis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::uint16_t distance =
      CheckedIntegerCast<std::uint16_t>(parameters.distance, "BivariateBicycleCode distance");
  codeDistances = {{'X', distance}, {'Z', distance}};
  supportedDecoderIdentifiers = {"BPOSD"};
  // No decoder is listed as distance preserving: errors can spread during a syndrome round, so fewer than d faults can
  // cause a logical error, and BP-OSD does not guarantee a minimum-weight correction.
}

std::string BivariateBicycleCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const auto [parsedParameters, rounds] = ParseEncodingArguments(encodingArgs);
  std::string canonical = FormatBivariateBicycleParameters(parsedParameters);
  if (rounds != parsedParameters.distance) {
    canonical += "|" + std::to_string(rounds);
  }
  return canonical;
}

void BivariateBicycleCode::Setup(Noise& noise) {
  (void)(noise);
  if (logicalQubits.size() != checks.logicalQubitCount) {
    const std::string expected = std::to_string(checks.logicalQubitCount);
    throw std::invalid_argument(
        "BivariateBicycleCode::Setup: " + GetEncodingIdentifier() + " has " + expected +
        " logical qubits, but the circuit uses " + std::to_string(logicalQubits.size()) + "; use k=" + expected +
        " in Memory");
  }
  if (noisyInitalization || noisyObservables) {
    throw std::invalid_argument("BivariateBicycleCode::Setup: noisy logical preparation and readout are not supported");
  }
  for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
    (void)(initialization);
    for (const auto& [observable, circuitIdentifier] : observableConfigs) {
      if (!observable.second.empty()) {
        throw std::invalid_argument(
            "BivariateBicycleCode::Setup: only fidelity readout is supported, but " + circuitIdentifier +
            " requests a Pauli observable");
      }
    }
  }

  encodedQubitCount = static_cast<std::uint64_t>(4 * parameters.l * parameters.m);
}

CircuitLayout BivariateBicycleCode::BuildStatePreparationCircuit(const PauliEigenstate& initialization) const {
  const std::size_t blockSize = parameters.l * parameters.m;
  std::vector<std::pair<char, bool>> targets(checks.logicalQubitCount, {'Z', true});
  std::vector<std::size_t> xRows;
  for (std::size_t row = 0; row < logicalQubits.size(); ++row) {
    const auto target = initialization.find(logicalQubits[row]);
    if (target == initialization.end()) {
      continue;
    }
    const char axis = target->second.first;
    if ((axis != 'X') && (axis != 'Y') && (axis != 'Z')) {
      throw std::invalid_argument("BivariateBicycleCode::BuildStatePreparationCircuit: axis must be X, Y or Z");
    }
    targets[row] = target->second;
    if (axis != 'Z') {
      xRows.push_back(row);
    }
  }
  std::vector<std::pair<std::string, std::vector<QubitCoordinates>>> gates;

  // The all-zero state has every Z check and logical Z at +1. In the reduced matrix no other row contains the pivot
  // of a row, so each Hadamard and its CNOTs set one X operator to +1 and keep the others. The Z operators that
  // commute with all rows keep their value.
  const Mod2RowEchelonResult xOperators =
      Mod2RowEchelon(Mod2VStack(checks.hx, SelectRows(logicalBasis.logicalX, xRows)), true);
  for (std::size_t row = 0; row < xOperators.rank; ++row) {
    // The pivot is the first one of its row.
    const std::vector<QubitCoordinates> support = GetOperatorSupport(xOperators.echelon, row, blockSize);
    gates.push_back({"H", {support.front()}});
    for (std::size_t index = 1; index < support.size(); ++index) {
      gates.push_back({"CNOT", {support.front(), support[index]}});
    }
  }

  for (std::size_t row = 0; row < targets.size(); ++row) {
    const auto [axis, plusEigen] = targets[row];
    if (axis == 'Y') {
      // Logical S: a phase i where the parity of the logical Z support is odd maps logical X to Y = i X Z.
      const std::vector<QubitCoordinates> support = GetOperatorSupport(logicalBasis.logicalZ, row, blockSize);
      for (std::size_t index = 1; index < support.size(); ++index) {
        gates.push_back({"CNOT", {support[index], support.front()}});
      }
      gates.push_back({"S", {support.front()}});
      for (std::size_t index = support.size() - 1; index > 0; --index) {
        gates.push_back({"CNOT", {support[index], support.front()}});
      }
    }
    if (!plusEigen) {
      const bool flipWithX = (axis == 'Z');
      const Mod2Matrix& flipOperators = (flipWithX ? logicalBasis.logicalX : logicalBasis.logicalZ);
      for (const QubitCoordinates& qubit : GetOperatorSupport(flipOperators, row, blockSize)) {
        gates.push_back({flipWithX ? "X" : "Z", {qubit}});
      }
    }
  }
  return ScheduleGates(gates);
}

Simulator BivariateBicycleCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  Simulator encodedState(simulatorIdentifier, encodedQubitCount);
  // The preparation uses only data qubits, while the circuit body also needs the check qubits.
  std::vector<QubitCoordinates> qubits;
  for (std::uint64_t index = 0; index < encodedQubitCount; ++index) {
    qubits.push_back(
        {CheckedIntegerCast<std::uint16_t>(index, "BivariateBicycleCode::EncodeState physical qubit index"), 0});
  }
  encodedState().RegisterQubits(qubits);
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }
  encodedState().Evolve(BuildStatePreparationCircuit(initializationState));
  return encodedState;
}

PauliOperator BivariateBicycleCode::EncodeObservable(const PauliOperator& observable) const {
  const std::size_t blockSize = parameters.l * parameters.m;
  PauliOperator encoded{observable.first, {}};
  for (const auto& [logicalQubit, axis] : observable.second) {
    if ((axis != 'X') && (axis != 'Y') && (axis != 'Z')) {
      throw std::invalid_argument("BivariateBicycleCode::EncodeObservable: axis must be X, Y or Z");
    }
    const std::size_t row = logicalQubitID.at(logicalQubit);
    PauliOperator logical{false, {}};
    if (axis != 'Z') {
      for (const QubitCoordinates& qubit : GetOperatorSupport(logicalBasis.logicalX, row, blockSize)) {
        logical.second[qubit] = 'X';
      }
    }
    std::size_t overlap = 0;
    if (axis != 'X') {
      for (const QubitCoordinates& qubit : GetOperatorSupport(logicalBasis.logicalZ, row, blockSize)) {
        const bool hasX = logical.second.contains(qubit);
        logical.second[qubit] = (hasX ? 'Y' : 'Z');
        overlap += (hasX ? 1 : 0);
      }
    }
    // Logical Y is i X Z, and X Z = -i Y on each of the w shared qubits. As w is odd, i (-i)^w = (-1)^((w - 1) / 2).
    logical.first = (overlap % 4 == 3);
    encoded = MultiplyPauliOperators(encoded, logical);
  }
  return encoded;
}

std::string BivariateBicycleCode::GetCalibrationModelTag() const {
  return std::to_string(HashBivariateBicycleLogicalBasis(logicalBasis));
}

std::size_t BivariateBicycleCode::GetEffectiveSyndromeRoundCount(const Noise& noise) const {
  return (noise.localization().RequiresFaultTolerance() ? configuredRounds : 1);
}

CircuitLayout BivariateBicycleCode::BuildSyndromeRound() const {
  const std::size_t blockSize = parameters.l * parameters.m;
  const std::size_t leftData = blockSize;
  const std::size_t rightData = 2 * blockSize;
  const auto ToQubit = [](const std::size_t index) -> QubitCoordinates {
    return {CheckedIntegerCast<std::uint16_t>(index, "BivariateBicycleCode::BuildSyndromeRound qubit index"), 0};
  };
  std::vector<QubitCoordinates> xChecks;
  std::vector<QubitCoordinates> zChecks;
  for (std::size_t check = 0; check < blockSize; ++check) {
    xChecks.push_back(ToQubit(check));
    zChecks.push_back(ToQubit(3 * blockSize + check));
  }

  CircuitLayout round(X_CHECK_CNOT_ORDER.size() + 2);
  round[0]["RX"] = xChecks;
  for (std::size_t step = 0; step < X_CHECK_CNOT_ORDER.size(); ++step) {
    const std::size_t xTerm = X_CHECK_CNOT_ORDER[step];
    const bool xUsesLeft = (xTerm < 3);
    const std::vector<std::size_t>& xNeighbors = (xUsesLeft ? checks.aNeighbors[xTerm] : checks.bNeighbors[xTerm - 3]);
    std::vector<QubitCoordinates>& xTargets = round[step + 1]["CNOT"];
    for (std::size_t check = 0; check < blockSize; ++check) {
      xTargets.push_back(xChecks[check]);
      xTargets.push_back(ToQubit((xUsesLeft ? leftData : rightData) + xNeighbors[check]));
    }

    // H_Z = [B^T | A^T], so the neighbor tables of A and B, read backwards, give the Z check of each data qubit.
    const std::size_t zTerm = Z_CHECK_CNOT_ORDER[step];
    const bool zUsesLeft = (zTerm < 3);
    const std::vector<std::size_t>& zNeighbors = (zUsesLeft ? checks.bNeighbors[zTerm] : checks.aNeighbors[zTerm - 3]);
    std::vector<QubitCoordinates>& zTargets = round[step]["CNOT"];
    for (std::size_t data = 0; data < blockSize; ++data) {
      zTargets.push_back(ToQubit((zUsesLeft ? leftData : rightData) + data));
      zTargets.push_back(zChecks[zNeighbors[data]]);
    }
  }
  round[6]["MZ"] = zChecks;
  round[7]["MX"] = xChecks;
  round[7]["RZ"] = zChecks;
  return round;
}

void BivariateBicycleCode::RegisterRoundDetectors(const std::size_t round) {
  const std::size_t blockSize = parameters.l * parameters.m;
  for (const DetectorFamily family : {DetectorFamily::X_CHECK, DetectorFamily::Z_CHECK}) {
    const std::size_t firstCheck = ((family == DetectorFamily::X_CHECK) ? 0 : 3 * blockSize);
    for (std::size_t check = 0; check < blockSize; ++check) {
      const QubitCoordinates checkQubit = {
          CheckedIntegerCast<std::uint16_t>(
              firstCheck + check, "BivariateBicycleCode::RegisterRoundDetectors qubit index"),
          0};
      Detector detector{{checkQubit, {static_cast<std::uint64_t>(round)}}};
      detector.family = family;
      detectors.push_back(std::move(detector));
    }
  }
}

CircuitLayout BivariateBicycleCode::BuildLogicalReadoutCircuit(const PauliEigenstate& initialization) const {
  // The reset that ends the last noisy round can fail, so the Z check qubits are reset again without noise.
  const CircuitLayout syndromeRound = BuildSyndromeRound();
  CircuitLayout readout = {{{"RZ", syndromeRound.back().at("RZ")}}};
  readout.insert(readout.end(), syndromeRound.begin(), syndromeRound.end());

  std::vector<std::pair<std::string, std::vector<QubitCoordinates>>> gates;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const auto target = initialization.find(logicalQubit);
    const char axis = ((target == initialization.end()) ? 'Z' : target->second.first);
    const PauliOperator logical = EncodeObservable({false, {{logicalQubit, axis}}});
    const QubitCoordinates& parityQubit = logical.second.begin()->first;

    // These gates map the logical operator to Z on the parity qubit. The inverse gates restore the state afterwards.
    std::vector<std::pair<std::string, std::vector<QubitCoordinates>>> inverseGates;
    for (const auto& [qubit, letter] : logical.second) {
      if (letter == 'Y') {
        gates.push_back({"St", {qubit}});
        inverseGates.push_back({"S", {qubit}});
      }
      if (letter != 'Z') {
        gates.push_back({"H", {qubit}});
        inverseGates.push_back({"H", {qubit}});
      }
    }
    for (const auto& [qubit, letter] : logical.second) {
      (void)(letter);
      if (qubit != parityQubit) {
        gates.push_back({"CNOT", {qubit, parityQubit}});
        inverseGates.push_back({"CNOT", {qubit, parityQubit}});
      }
    }
    gates.push_back({"MZ", {parityQubit}});
    gates.insert(gates.end(), inverseGates.rbegin(), inverseGates.rend());
  }
  const CircuitLayout logicalMeasurements = ScheduleGates(gates);
  readout.insert(readout.end(), logicalMeasurements.begin(), logicalMeasurements.end());
  return readout;
}

void BivariateBicycleCode::EncodeCircuit(Noise& noise) {
  detectors.clear();
  encodedCircuit.clear();
  encodedIdealObservableCircuits.clear();

  // Code-capacity noise acts on the first layer and skips qubits whose first operation is a reset, so that layer idles
  // the data qubits and resets the Z check qubits. The first operation of the X check qubits is already a reset.
  const std::size_t blockSize = parameters.l * parameters.m;
  const CircuitLayout syndromeRound = BuildSyndromeRound();
  InstructionCycle startingLayer = {{"RZ", syndromeRound.back().at("RZ")}};
  for (std::size_t index = blockSize; index < 3 * blockSize; ++index) {
    startingLayer["I"].push_back(
        {CheckedIntegerCast<std::uint16_t>(index, "BivariateBicycleCode::EncodeCircuit data qubit index"), 0});
  }

  const std::size_t roundCount = GetEffectiveSyndromeRoundCount(noise);
  std::size_t nextRound = 0;
  for (const InstructionCycle& logicalCycle : logicalCircuit) {
    for (const auto& [operation, qubits] : logicalCycle) {
      (void)(qubits);
      if (operation != "I") {
        throw std::invalid_argument(
            "BivariateBicycleCode::EncodeCircuit: only the logical operation I is supported, got '" + operation + "'");
      }
    }
    CircuitLayout block = {startingLayer};
    for (std::size_t round = 0; round < roundCount; ++round) {
      block.insert(block.end(), syndromeRound.begin(), syndromeRound.end());
      RegisterRoundDetectors(nextRound++);
    }
    encodedCircuit.push_back({std::move(block)});
  }

  RegisterRoundDetectors(nextRound);
  for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
    const CircuitLayout readout = BuildLogicalReadoutCircuit(initialization);
    for (const auto& [observable, circuitIdentifier] : observableConfigs) {
      (void)(circuitIdentifier);
      encodedIdealObservableCircuits.emplace(
          std::make_pair(initialization, observable), std::vector<std::vector<CircuitLayout>>{{readout}});
    }
  }
}

std::unordered_map<std::string, QubitOutcomes> BivariateBicycleCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  const auto correctionsByDecoder =
      DecodeReadoutContext(decoding, ExtractDetectorFlips(state), initialization, observable);
  const QubitOutcomes signs = ReadLogicalSigns(state, initialization);
  std::unordered_map<std::string, QubitOutcomes> registers;
  for (const auto& [decoderIdentifier, corrections] : correctionsByDecoder) {
    registers[decoderIdentifier] = ApplyLogicalCorrections(signs, corrections, initialization);
  }
  return registers;
}

QubitOutcomes BivariateBicycleCode::ApplyLogicalCorrections(
    QubitOutcomes signs,
    const QubitPauliCorrections& corrections,
    const PauliEigenstate& initialization) const {
  for (const auto& [logicalQubit, letters] : corrections) {
    const auto target = initialization.find(logicalQubit);
    const char axis = ((target == initialization.end()) ? 'Z' : target->second.first);
    std::int8_t& sign = signs.at(logicalQubit);
    for (const char letter : letters) {
      if (letter != 'I' && letter != axis) {
        sign = static_cast<std::int8_t>(-sign);
      }
    }
  }
  return signs;
}

std::vector<std::vector<std::pair<std::uint64_t, std::int8_t>>> BivariateBicycleCode::GetCheckMeasurements(
    const Simulator& state) const {
  const std::size_t blockSize = parameters.l * parameters.m;
  std::vector<std::vector<std::pair<std::uint64_t, std::int8_t>>> measurements(2 * blockSize);
  for (const auto& [cycle, outcomes] : state().GetMeasurementRegister()) {
    for (const auto& [qubit, outcome] : outcomes) {
      const std::size_t index = qubit.front();
      // Random outcomes are recorded as +2 or -2, so only the sign is kept.
      const std::int8_t sign = ((outcome < 0) ? std::int8_t{-1} : std::int8_t{1});
      if (index < blockSize) {
        measurements[index].emplace_back(cycle, sign);
      } else if (index >= 3 * blockSize) {
        measurements[index - 2 * blockSize].emplace_back(cycle, sign);
      }
    }
  }
  const std::size_t roundCount = detectors.size() / measurements.size();
  for (const auto& checkMeasurements : measurements) {
    if (checkMeasurements.size() != roundCount) {
      throw std::runtime_error(
          "BivariateBicycleCode::GetCheckMeasurements: a check has " + std::to_string(checkMeasurements.size()) +
          " measurements, but " + std::to_string(roundCount) + " rounds are registered");
    }
  }
  return measurements;
}

std::vector<Detector> BivariateBicycleCode::ExtractDetectorFlips(const Simulator& state) const {
  const auto measurements = GetCheckMeasurements(state);
  std::vector<Detector> flips;
  for (std::size_t index = 0; index < detectors.size(); ++index) {
    const std::size_t round = index / measurements.size();
    const auto& checkMeasurements = measurements[index % measurements.size()];
    const std::int8_t previous = ((round == 0) ? std::int8_t{1} : checkMeasurements[round - 1].second);
    if (checkMeasurements[round].second != previous) {
      flips.push_back(detectors[index]);
    }
  }
  return flips;
}

std::vector<std::pair<FaultOutcome, AffineBit>> BivariateBicycleCode::ExtractSymbolicFaultParities(
    const Simulator& state,
    const PauliEigenstate& initialization,
    const FaultOutcome& reference) const {
  const auto& analyzed = dynamic_cast<const StabilizerState&>(state());
  const auto measurements = GetCheckMeasurements(state);
  std::vector<std::pair<FaultOutcome, AffineBit>> parities;
  for (std::size_t index = 0; index < detectors.size(); ++index) {
    const std::size_t round = index / measurements.size();
    const auto& checkMeasurements = measurements[index % measurements.size()];
    const Detector& detector = detectors[index];
    const QubitCoordinates& checkQubit = detector.begin()->first;
    AffineBit parity = analyzed.RegisteredSymbolicOutcome(checkMeasurements[round].first, checkQubit);
    if (round > 0) {
      parity ^= analyzed.RegisteredSymbolicOutcome(checkMeasurements[round - 1].first, checkQubit);
    }
    parity.constant = (std::ranges::find(reference.detectors, detector) != reference.detectors.end());
    FaultOutcome output;
    output.detectors.push_back(detector);
    parities.emplace_back(std::move(output), std::move(parity));
  }
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const auto target = initialization.find(logicalQubit);
    const char axis = ((target == initialization.end()) ? 'Z' : target->second.first);
    AffineBit parity = analyzed.SymbolicPauliSign(EncodeObservable({false, {{logicalQubit, axis}}}));
    parity.constant = reference.observables.contains(logicalQubit);
    FaultOutcome output;
    output.observables[logicalQubit] = {(axis == 'X') ? 'Z' : 'X'};
    parities.emplace_back(std::move(output), std::move(parity));
  }
  return parities;
}

QubitOutcomes BivariateBicycleCode::ReadLogicalSigns(const Simulator& state, const PauliEigenstate& initialization)
    const {
  QubitOutcomes signs;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const auto target = initialization.find(logicalQubit);
    const char axis = ((target == initialization.end()) ? 'Z' : target->second.first);
    const PauliOperator logical = EncodeObservable({false, {{logicalQubit, axis}}});
    const double expectation = (logical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logical);
    if (std::abs(expectation) < 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE) {
      throw std::runtime_error("BivariateBicycleCode::ReadLogicalSigns: a logical operator has no definite sign");
    }
    signs[logicalQubit] = ((expectation < 0.0) ? std::int8_t{-1} : std::int8_t{1});
  }
  return signs;
}

QubitPauliCorrections BivariateBicycleCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  const QubitOutcomes signs = ReadLogicalSigns(state, referenceInitialization);
  QubitPauliCorrections flips;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const auto target = referenceInitialization.find(logicalQubit);
    const auto [axis, plusEigen] =
        ((target == referenceInitialization.end()) ? std::pair<char, bool>{'Z', true} : target->second);
    if (signs.at(logicalQubit) != (plusEigen ? 1 : -1)) {
      flips[logicalQubit] = {(axis == 'X') ? 'Z' : 'X'};
    }
  }
  return flips;
}

std::unique_ptr<EncodingBase> BivariateBicycleCode::Clone() const {
  return std::make_unique<BivariateBicycleCode>(*this);
}

std::unordered_map<std::string, double> BivariateBicycleCode::DecodeObservableExpectations(
    Decoding&,
    const Simulator&,
    const PauliEigenstate&,
    const PauliOperator&) {
  throw std::logic_error("BivariateBicycleCode::DecodeObservableExpectations: only fidelity readout is supported");
}

FidelityPredictor BivariateBicycleCode::GetFidelityPredictor(
    const std::string& args,
    const FidelityFitRequest& request) {
  FidelityFitRequest bounded = request;
  bounded.tailFidelity = GetLargeFaultFidelity(args);
  return GetBoundedStretchedFidelityPredictor(bounded);
}

double BivariateBicycleCode::GetLargeFaultFidelity(const std::string& args) {
  const BivariateBicycleParameters parameters = ParseEncodingArguments(args).first;
  const std::size_t logicalQubitCount = BuildBivariateBicycleCheckMatrices(parameters).logicalQubitCount;
  return std::exp2(-static_cast<double>(logicalQubitCount));
}
