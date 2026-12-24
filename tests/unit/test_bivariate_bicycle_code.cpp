////////////////////////////////////////////////////////////
/// @file test_bivariate_bicycle_code.cpp
/// @brief Tests for the check matrices and logical operators of bivariate bicycle codes.
///
/// This test file checks:
/// - Parsing, formatting and validation of code parameters
/// - Check matrices and neighbor tables against a separate Kronecker-product construction
/// - The logical basis of every preset, from the greedy pairing and from the pairing by inversion
/// - Reproducibility of the basis and rejection of invalid ones
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/BivariateBicycleCode.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct BivariateBicyclePresetCase
/// @brief Expected properties of one preset.
////////////////////////////////////////////////////////////
struct BivariateBicyclePresetCase {
    ////////////////////////////////////////////////////////////
    /// @brief Preset name, equal to the number n of data qubits.
    ////////////////////////////////////////////////////////////
    std::string name;

    ////////////////////////////////////////////////////////////
    /// @brief Number of logical qubits.
    ////////////////////////////////////////////////////////////
    std::size_t logicalQubitCount;

    ////////////////////////////////////////////////////////////
    /// @brief Code distance.
    ////////////////////////////////////////////////////////////
    std::size_t distance;

    ////////////////////////////////////////////////////////////
    /// @brief The same code written out as custom parameters.
    ////////////////////////////////////////////////////////////
    std::string customText;

    ////////////////////////////////////////////////////////////
    /// @brief Fingerprint() of the logical basis.
    ////////////////////////////////////////////////////////////
    std::uint64_t fingerprint;
};

////////////////////////////////////////////////////////////
/// @brief Prints a preset case by name in test output.
///
/// @param stream Output stream.
/// @param preset Preset case.
/// @return @p stream.
////////////////////////////////////////////////////////////
static std::ostream& operator<<(std::ostream& stream, const BivariateBicyclePresetCase& preset) {
  return stream << preset.name;
}

////////////////////////////////////////////////////////////
/// @brief Hashes both matrices of a logical basis.
///
/// @param basis Basis to hash.
/// @return 64-bit hash of the entries of logicalX followed by those of logicalZ, row by row.
////////////////////////////////////////////////////////////
static std::uint64_t Fingerprint(const BivariateBicycleLogicalBasis& basis) {
  std::uint64_t hash = FNV1A_64_OFFSET_BASIS;
  for (const Mod2Matrix& operators : {basis.logicalX, basis.logicalZ}) {
    hash = HashFnv1a64(
        std::string_view(reinterpret_cast<const char*>(operators.data()), static_cast<std::size_t>(operators.size())),
        hash);
  }
  return hash;
}

////////////////////////////////////////////////////////////
/// @brief Builds a power of the cyclic shift S, whose row r has its one at column r + 1, by repeated multiplication.
///
/// @param size Size of the matrix.
/// @param power Exponent.
/// @return Matrix S^power.
////////////////////////////////////////////////////////////
static Mod2Matrix CyclicShiftPower(const Eigen::Index size, const Eigen::Index power) {
  Mod2Matrix shift = Mod2Matrix::Zero(size, size);
  for (Eigen::Index row = 0; row + 1 < size; ++row) {
    shift(row, row + 1) = 1;
  }
  shift(size - 1, 0) = 1;
  Mod2Matrix result = Mod2Identity(static_cast<std::size_t>(size));
  for (Eigen::Index step = 0; step < power; ++step) {
    result = Mod2Multiply(result, shift);
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Builds the matrix of x^i y^j as the Kronecker product of S_l^i and S_m^j.
///
/// @param l Order of x.
/// @param m Order of y.
/// @param i Exponent of x.
/// @param j Exponent of y.
/// @return Matrix of size l m.
////////////////////////////////////////////////////////////
static Mod2Matrix ShiftProduct(const Eigen::Index l, const Eigen::Index m, const Eigen::Index i, const Eigen::Index j) {
  const Mod2Matrix outer = CyclicShiftPower(l, i);
  const Mod2Matrix inner = CyclicShiftPower(m, j);
  Mod2Matrix product(l * m, l * m);
  for (Eigen::Index row = 0; row < l; ++row) {
    for (Eigen::Index column = 0; column < l; ++column) {
      product.block(row * m, column * m, m, m) = outer(row, column) * inner;
    }
  }
  return product;
}

////////////////////////////////////////////////////////////
/// @brief Builds the coefficient vector of a polynomial.
///
/// @param exponents Exponents (i, j) of its terms.
/// @param l Order of x.
/// @param m Order of y.
/// @return Coefficients, with x^i y^j at index i m + j.
////////////////////////////////////////////////////////////
static Mod2Vector MakePolynomial(
    const std::vector<std::pair<int, int>>& exponents,
    const Eigen::Index l,
    const Eigen::Index m) {
  Mod2Vector polynomial = Mod2Vector::Zero(l * m);
  for (const auto& [i, j] : exponents) {
    polynomial(i * m + j) = 1;
  }
  return polynomial;
}

////////////////////////////////////////////////////////////
/// @class BivariateBicyclePresetTest
/// @brief Runs a test on every preset.
////////////////////////////////////////////////////////////
class BivariateBicyclePresetTest : public testing::TestWithParam<BivariateBicyclePresetCase> {};

////////////////////////////////////////////////////////////
/// @brief A preset parses to the same parameters as its written-out form, and both format to the preset name.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, ParsesAndFormats) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  EXPECT_EQ(parameters, ParseBivariateBicycleParameters(GetParam().customText));
  EXPECT_EQ(FormatBivariateBicycleParameters(parameters), GetParam().name);
  EXPECT_EQ(parameters.distance, GetParam().distance);
}

////////////////////////////////////////////////////////////
/// @brief A preset has the published n and k, and its X and Z checks commute and have weight six.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, HasPublishedCodeParameters) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  EXPECT_EQ(std::to_string(checks.hx.cols()), GetParam().name);
  EXPECT_EQ(checks.logicalQubitCount, GetParam().logicalQubitCount);
  EXPECT_TRUE(Mod2Multiply(checks.hx, checks.hz.transpose()).isZero());
  EXPECT_TRUE((checks.hx.cast<int>().rowwise().sum().array() == 6).all());
  EXPECT_TRUE((checks.hz.cast<int>().rowwise().sum().array() == 6).all());
}

////////////////////////////////////////////////////////////
/// @brief The check matrices and neighbor tables agree with sums of Kronecker products of cyclic shifts.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, MatchesKroneckerConstruction) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const Eigen::Index l = static_cast<Eigen::Index>(parameters.l);
  const Eigen::Index m = static_cast<Eigen::Index>(parameters.m);
  const auto Sum = [&](const std::array<BivariateBicycleTerm, 3>& terms,
                       const std::array<std::vector<std::size_t>, 3>& neighbors) {
    Mod2Matrix sum = Mod2Matrix::Zero(l * m, l * m);
    for (std::size_t term = 0; term < 3; ++term) {
      const Mod2Matrix shift = ShiftProduct(
          l, m, static_cast<Eigen::Index>(terms[term].xExponent), static_cast<Eigen::Index>(terms[term].yExponent));
      Mod2RowAdjacency adjacency;
      for (const std::size_t column : neighbors[term]) {
        adjacency.push_back({column});
      }
      EXPECT_EQ(adjacency, Mod2ToRowAdjacency(shift));
      sum += shift;
    }
    return sum;
  };
  const Mod2Matrix a = Sum(parameters.aTerms, checks.aNeighbors);
  const Mod2Matrix b = Sum(parameters.bTerms, checks.bNeighbors);
  EXPECT_EQ(checks.hx, Mod2HStack(a, b));
  EXPECT_EQ(checks.hz, Mod2HStack(b.transpose(), a.transpose()));
}

////////////////////////////////////////////////////////////
/// @brief The matrices of every monomial and of A and B agree with Kronecker products of cyclic shifts.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PolynomialMatrixMatchesKroneckerConstruction) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const Eigen::Index l = static_cast<Eigen::Index>(parameters.l);
  const Eigen::Index m = static_cast<Eigen::Index>(parameters.m);
  for (int i = 0; i < l; ++i) {
    for (int j = 0; j < m; ++j) {
      EXPECT_EQ(
          BuildBivariateBicyclePolynomialMatrix(MakePolynomial({{i, j}}, l, m), parameters.l, parameters.m),
          ShiftProduct(l, m, i, j))
          << "x^" << i << " y^" << j;
    }
  }
  for (const std::array<BivariateBicycleTerm, 3>& terms : {parameters.aTerms, parameters.bTerms}) {
    std::vector<std::pair<int, int>> exponents;
    Mod2Matrix expected = Mod2Matrix::Zero(l * m, l * m);
    for (const BivariateBicycleTerm& term : terms) {
      exponents.emplace_back(static_cast<int>(term.xExponent), static_cast<int>(term.yExponent));
      expected += ShiftProduct(l, m, exponents.back().first, exponents.back().second);
    }
    EXPECT_EQ(
        BuildBivariateBicyclePolynomialMatrix(MakePolynomial(exponents, l, m), parameters.l, parameters.m), expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief The polynomials f, g, h satisfy B f = 0 and g B + h A = 0 as row vectors.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, FindsPolynomialsInTheLeftKernels) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalPolynomials polynomials = FindBivariateBicycleLogicalPolynomials(parameters, checks);
  const Mod2Matrix a = checks.hx.leftCols(checks.hx.rows());
  const Mod2Matrix b = checks.hx.rightCols(checks.hx.rows());
  EXPECT_TRUE(Mod2Multiply(polynomials.f.transpose(), b).isZero());
  EXPECT_EQ(Mod2Multiply(polynomials.g.transpose(), b), Mod2Multiply(polynomials.h.transpose(), a));
  EXPECT_FALSE(polynomials.h.isZero());
}

////////////////////////////////////////////////////////////
/// @brief The operator families commute with the checks and have the documented commutation relations.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, OperatorFamiliesHaveDocumentedCommutation) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalPolynomials polynomials = FindBivariateBicycleLogicalPolynomials(parameters, checks);
  const BivariateBicycleOperatorFamilies families =
      BuildBivariateBicycleOperatorFamilies(polynomials, parameters.l, parameters.m);

  const Mod2Matrix product = Mod2Multiply(
      BuildBivariateBicyclePolynomialMatrix(polynomials.f, parameters.l, parameters.m),
      BuildBivariateBicyclePolynomialMatrix(polynomials.h, parameters.l, parameters.m));
  EXPECT_EQ(families.commutation, product);
  EXPECT_EQ(2 * Mod2Rank(product), checks.logicalQubitCount);
  EXPECT_EQ(Mod2Multiply(families.xUnprimed, families.zUnprimed.transpose()), product);
  EXPECT_EQ(Mod2Multiply(families.xPrimed, families.zPrimed.transpose()), product);
  EXPECT_TRUE(Mod2Multiply(families.xUnprimed, families.zPrimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(families.xPrimed, families.zUnprimed.transpose()).isZero());

  EXPECT_TRUE(Mod2Multiply(checks.hz, families.xUnprimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hz, families.xPrimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hx, families.zUnprimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hx, families.zPrimed.transpose()).isZero());
}

////////////////////////////////////////////////////////////
/// @brief The greedy pairing succeeds on a preset without combining Z operators.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PairsGreedily) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const std::size_t pairCount = checks.logicalQubitCount / 2;
  const std::optional<BivariateBicyclePairing> pairing =
      PairBivariateBicycleOperatorsGreedily(families.commutation, pairCount);
  ASSERT_TRUE(pairing.has_value());
  EXPECT_EQ(pairing->zCombination, Mod2Identity(pairCount));
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, *pairing)));
}

////////////////////////////////////////////////////////////
/// @brief The pairing by inversion gives a valid basis on a preset.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PairsByInversion) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const BivariateBicyclePairing pairing =
      PairBivariateBicycleOperatorsByInversion(families.commutation, checks.logicalQubitCount / 2);
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, pairing)));
}

////////////////////////////////////////////////////////////
/// @brief The basis of a preset is the same on every call and equals the stored fingerprint.
///
/// Fault data on disk refers to logical qubits by index, so a changed fingerprint makes such data invalid.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, HasReproducibleBasis) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis first = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const BivariateBicycleLogicalBasis second = BuildBivariateBicycleLogicalBasis(parameters, checks);
  EXPECT_NO_THROW(ValidateBivariateBicycleLogicalBasis(checks, first));
  EXPECT_EQ(first.logicalX, second.logicalX);
  EXPECT_EQ(first.logicalZ, second.logicalZ);
  EXPECT_EQ(Fingerprint(first), GetParam().fingerprint);
}

////////////////////////////////////////////////////////////
/// @brief Runs the preset tests on all five presets.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    Presets,
    BivariateBicyclePresetTest,
    testing::Values(
        BivariateBicyclePresetCase{"72", 12, 6, "6|6|x3+y1+y2|y3+x1+x2|6", 0x7ba8b1471d9aa845ULL},
        BivariateBicyclePresetCase{"90", 8, 10, "15|3|x9+y1+y2|1+x2+x7|10", 0x3e578c4a32f2db9dULL},
        BivariateBicyclePresetCase{"108", 8, 10, "9|6|x3+y1+y2|y3+x1+x2|10", 0x189398f339208551ULL},
        BivariateBicyclePresetCase{"144", 12, 12, "12|6|x3+y1+y2|y3+x1+x2|12", 0x345edc0360bfd44dULL},
        BivariateBicyclePresetCase{"288", 12, 18, "12|12|x3+y2+y7|y3+x1+x2|18", 0x4eb1d86be7b75f89ULL}),
    [](const testing::TestParamInfo<BivariateBicyclePresetCase>& info) { return "N" + info.param.name; });

////////////////////////////////////////////////////////////
/// @brief Whitespace, omitted exponents and unreduced exponents normalize, and mixed monomials are kept.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, NormalizesCustomText) {
  const auto Normalize = [](const std::string& text) {
    return FormatBivariateBicycleParameters(ParseBivariateBicycleParameters(text));
  };
  EXPECT_EQ(Normalize(" 12 | 6 | x3 + y + y2 | y9 + x + x14 | 12 "), "144");
  EXPECT_EQ(Normalize("12|6|x3+y+y2|y3+x+x2|11"), "12|6|x3+y1+y2|y3+x1+x2|11");
  EXPECT_EQ(Normalize("5|7|x5+x2y+xy3|x0y7+x+y|3"), "5|7|1+x2y1+x1y3|1+x1+y1|3");
}

////////////////////////////////////////////////////////////
/// @brief The order of the terms is kept: it changes the neighbor tables and the name but not the check matrices.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, KeepsTermOrder) {
  const BivariateBicycleParameters preset = ParseBivariateBicycleParameters("144");
  const BivariateBicycleParameters swapped = ParseBivariateBicycleParameters("12|6|y1+x3+y2|y3+x1+x2|12");
  EXPECT_NE(preset, swapped);
  EXPECT_EQ(FormatBivariateBicycleParameters(swapped), "12|6|y1+x3+y2|y3+x1+x2|12");

  const BivariateBicycleCheckMatrices presetChecks = BuildBivariateBicycleCheckMatrices(preset);
  const BivariateBicycleCheckMatrices swappedChecks = BuildBivariateBicycleCheckMatrices(swapped);
  EXPECT_EQ(presetChecks.hx, swappedChecks.hx);
  EXPECT_EQ(presetChecks.hz, swappedChecks.hz);
  EXPECT_EQ(presetChecks.aNeighbors[0], swappedChecks.aNeighbors[1]);
  EXPECT_EQ(presetChecks.aNeighbors[1], swappedChecks.aNeighbors[0]);
  EXPECT_NE(presetChecks.aNeighbors[0], swappedChecks.aNeighbors[0]);
}

////////////////////////////////////////////////////////////
/// @brief Malformed text, unknown presets and repeated terms are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, RejectsInvalidText) {
  for (const char* text :
       {"",
        "100",
        "0",
        "-72",
        "12|6|x3+y1+y2|y3+x1+x2",
        "12|6|x3+y1+y2|y3+x1+x2|12|3",
        "0|6|x3+y1+y2|y3+x1+x2|12",
        "12|0|x3+y1+y2|y3+x1+x2|12",
        "12|6|x3+y1+y2|y3+x1+x2|0",
        "12|6|x3+y1|y3+x1+x2|12",
        "12|6|x3+y1+y2+1|y3+x1+x2|12",
        "12|6|x3+y1+|y3+x1+x2|12",
        "12|6|x3+y1+z2|y3+x1+x2|12",
        "12|6|x3+y1+y2x1|y3+x1+x2|12",
        "12|6|x3+y1+x-1|y3+x1+x2|12",
        "12|6|x3+y1+y7|y3+x1+x2|12",
        "12|6|x3+y1+y2|1+x12+x2|12"}) {
    EXPECT_THROW(ParseBivariateBicycleParameters(text), std::invalid_argument) << text;
  }
}

////////////////////////////////////////////////////////////
/// @brief A block of the largest supported size is accepted; larger blocks, also when l m overflows, are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, LimitsBlockSize) {
  EXPECT_NO_THROW(ParseBivariateBicycleParameters("128|128|x3+y1+y2|y3+x1+x2|12"));
  EXPECT_THROW(ParseBivariateBicycleParameters("129|128|x3+y1+y2|y3+x1+x2|12"), std::overflow_error);
  EXPECT_THROW(ParseBivariateBicycleParameters("4294967296|4294967296|x3+y1+y2|y3+x1+x2|12"), std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief Parameters that are filled in directly are checked for zero values, unreduced exponents, repeated terms and
/// size.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, ValidatesParametersFilledInDirectly) {
  const BivariateBicycleParameters valid = ParseBivariateBicycleParameters("144");
  EXPECT_NO_THROW(ValidateBivariateBicycleParameters(valid));
  EXPECT_THROW(ValidateBivariateBicycleParameters({}), std::invalid_argument);

  for (std::size_t BivariateBicycleParameters::* const field :
       {&BivariateBicycleParameters::l, &BivariateBicycleParameters::m, &BivariateBicycleParameters::distance}) {
    BivariateBicycleParameters zeroField = valid;
    zeroField.*field = 0;
    EXPECT_THROW(ValidateBivariateBicycleParameters(zeroField), std::invalid_argument);
  }

  BivariateBicycleParameters unreducedX = valid;
  unreducedX.aTerms[0].xExponent = valid.l;
  EXPECT_THROW(ValidateBivariateBicycleParameters(unreducedX), std::invalid_argument);

  BivariateBicycleParameters unreducedY = valid;
  unreducedY.bTerms[2].yExponent = valid.m;
  EXPECT_THROW(ValidateBivariateBicycleParameters(unreducedY), std::invalid_argument);

  BivariateBicycleParameters repeatedTerm = valid;
  repeatedTerm.bTerms[2] = repeatedTerm.bTerms[0];
  EXPECT_THROW(ValidateBivariateBicycleParameters(repeatedTerm), std::invalid_argument);

  BivariateBicycleParameters largeBlock = valid;
  largeBlock.l = BIVARIATE_BICYCLE_MAX_BLOCK_SIZE;
  EXPECT_THROW(ValidateBivariateBicycleParameters(largeBlock), std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief The zero polynomial gives the zero matrix, and a polynomial of the wrong length is rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicyclePolynomialMatrixTest, HandlesZeroAndRejectsWrongLength) {
  EXPECT_TRUE(BuildBivariateBicyclePolynomialMatrix(Mod2Vector::Zero(12), 4, 3).isZero());
  EXPECT_THROW(BuildBivariateBicyclePolynomialMatrix(Mod2Vector::Zero(11), 4, 3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief A code without logical qubits is rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCheckMatricesTest, RejectsCodeWithoutLogicalQubits) {
  EXPECT_THROW(
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters("5|5|1+x1+x2|1+y1+y2|2")),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Polynomials that are published for the 144-qubit code and their monomials n_i and m_i give a valid basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, AcceptsPublishedOperatorsOfTheGrossCode) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters("144"));
  BivariateBicycleLogicalPolynomials polynomials;
  polynomials.f = MakePolynomial(
      {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 0}, {1, 3}, {5, 3}, {7, 3}, {11, 3}}, 12, 6);
  polynomials.g = MakePolynomial({{1, 0}, {2, 1}, {0, 2}, {1, 2}, {2, 3}, {0, 4}}, 12, 6);
  polynomials.h = MakePolynomial({{0, 0}, {0, 1}, {1, 1}, {0, 2}, {0, 3}, {1, 3}}, 12, 6);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(polynomials, 12, 6);

  BivariateBicyclePairing pairing;
  pairing.xRows = {0, 1, 13, 17, 20, 24};
  pairing.zRows = {1, 5, 7, 0, 24, 32};
  pairing.zCombination = Mod2Identity(6);
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, pairing)));
}

////////////////////////////////////////////////////////////
/// @brief A code on which the greedy pairing fails still gets a valid basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, FallsBackToInversion) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("28|14|x26+y6+y8|y7+x9+x20|24");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  EXPECT_EQ(checks.logicalQubitCount, 24);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  EXPECT_FALSE(PairBivariateBicycleOperatorsGreedily(families.commutation, 12).has_value());
  EXPECT_NO_THROW(BuildBivariateBicycleLogicalBasis(parameters, checks));
}

////////////////////////////////////////////////////////////
/// @brief Inversion combines Z operators where no direct pairing exists and rejects a rank that is too low.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, InvertsAMatrixWithoutADirectPairing) {
  // Rows 0 and 1 and columns 0 and 1 are the only independent pairs, and they form no permutation matrix.
  Mod2Matrix commutation(3, 3);
  commutation << 1, 1, 0, 1, 0, 0, 0, 0, 0;
  EXPECT_FALSE(PairBivariateBicycleOperatorsGreedily(commutation, 2).has_value());
  const BivariateBicyclePairing pairing = PairBivariateBicycleOperatorsByInversion(commutation, 2);
  Mod2Matrix block(2, 2);
  for (Eigen::Index row = 0; row < 2; ++row) {
    for (Eigen::Index column = 0; column < 2; ++column) {
      block(row, column) = commutation(
          static_cast<Eigen::Index>(pairing.xRows[static_cast<std::size_t>(row)]),
          static_cast<Eigen::Index>(pairing.zRows[static_cast<std::size_t>(column)]));
    }
  }
  EXPECT_EQ(Mod2Multiply(block, pairing.zCombination.transpose()), Mod2Identity(2));
  EXPECT_NE(pairing.zCombination, Mod2Identity(2));
  EXPECT_THROW(PairBivariateBicycleOperatorsByInversion(commutation, 3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The search reports polynomials that cannot reach the stated number of logical qubits.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, ReportsMissingPolynomials) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  checks.logicalQubitCount += 2;
  EXPECT_THROW(FindBivariateBicycleLogicalPolynomials(parameters, checks), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Validation rejects a missing row, a broken commutation relation, a wrong pairing and an empty basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, RejectsInvalidBasis) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis valid = BuildBivariateBicycleLogicalBasis(parameters, checks);
  ASSERT_NO_THROW(ValidateBivariateBicycleLogicalBasis(checks, valid));

  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, {}), std::runtime_error);

  BivariateBicycleLogicalBasis missingRow = valid;
  missingRow.logicalX = valid.logicalX.topRows(valid.logicalX.rows() - 1);
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, missingRow), std::runtime_error);

  BivariateBicycleLogicalBasis flippedZEntry = valid;
  flippedZEntry.logicalZ(0, 0) ^= 1;
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, flippedZEntry), std::runtime_error);

  BivariateBicycleLogicalBasis flippedXEntry = valid;
  flippedXEntry.logicalX(0, 0) ^= 1;
  try {
    ValidateBivariateBicycleLogicalBasis(checks, flippedXEntry);
    ADD_FAILURE() << "a logical X operator that anticommutes with a Z check was accepted";
  } catch (const std::runtime_error& error) {
    // The flipped entry can also break the pairing, so the message shows which check rejected the basis.
    EXPECT_NE(std::string(error.what()).find("logical X operator anticommutes with a Z check"), std::string::npos)
        << error.what();
  }

  BivariateBicycleLogicalBasis swappedRows = valid;
  swappedRows.logicalX.row(0) = valid.logicalX.row(1);
  swappedRows.logicalX.row(1) = valid.logicalX.row(0);
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, swappedRows), std::runtime_error);
}
