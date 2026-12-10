/*
Vertex fitting code
*/
#include <TMath.h>
#include <TVectorD.h>
#include <TVector3.h>
#include <TMatrixD.h>
#include <TMatrixDSym.h>
#include <TMatrixDSymEigen.h>
#include <memory>
#include <optional>
#include "VertexFit.h"
#include <Math/SMatrix.h>
#include <Math/SVector.h>
//
// Fixed-size linear algebra for the vertex fit loop.
//
// The fit works on 3x3, 3x5 and 5x5 matrices. Doing it with TMatrixD/TVectorD
// spends most of the time creating and destroying temporaries, so the fit loop
// uses ROOT::Math::SMatrix/SVector storage instead. The products are written
// out below with the same summation order as the TMatrixT/TMatrixTSym/TVectorT
// routines they replace (AMultB, Similarity, Rank1Update, Add, Dot). Results
// still differ from the TMatrix code in the last bits (libMatrix is compiled
// with FMA contraction and vectorisation), and the fit amplifies such
// differences in ill-conditioned cases, so agreement is at the level of
// rounding, not bit-identical. Symmetric matrices are kept in full storage, as
// TMatrixDSym does.
//
namespace {
	using ROOT::Math::SMatrix;
	using ROOT::Math::SVector;
	typedef SMatrix<double, 2, 2> M22;
	typedef SMatrix<double, 2, 3> M23;
	typedef SMatrix<double, 3, 2> M32;
	typedef SMatrix<double, 3, 3> M33;
	typedef SMatrix<double, 3, 5> M35;
	typedef SMatrix<double, 5, 3> M53;
	typedef SMatrix<double, 5, 5> M55;
	typedef SVector<double, 2> V2;
	typedef SVector<double, 3> V3;
	typedef SVector<double, 5> V5;
	//
	// a*b (TMatrixT AMultB)
	template <unsigned int N, unsigned int K, unsigned int M>
	SMatrix<double, N, M> mult(const SMatrix<double, N, K>& a, const SMatrix<double, K, M>& b)
	{
		SMatrix<double, N, M> c;
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = 0; j < M; j++) {
				double cij = 0;
				for (unsigned int k = 0; k < K; k++) cij += a(i, k) * b(k, j);
				c(i, j) = cij;
			}
		return c;
	}
	//
	// b*s*b' for symmetric s (TMatrixTSym::Similarity(b)): upper triangle
	// computed, lower triangle copied
	template <unsigned int N, unsigned int M>
	SMatrix<double, N, N> similarity(const SMatrix<double, N, M>& b, const SMatrix<double, M, M>& s)
	{
		const SMatrix<double, N, M> bs = mult(b, s);
		SMatrix<double, N, N> c;
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = i; j < N; j++) {
				double cij = 0;
				for (unsigned int k = 0; k < M; k++) cij += bs(i, k) * b(j, k);
				c(i, j) = cij;
			}
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = 0; j < i; j++) c(i, j) = c(j, i);
		return c;
	}
	//
	// v'*s*v (TMatrixTSym::Similarity(v))
	template <unsigned int N>
	double similarity(const SVector<double, N>& v, const SMatrix<double, N, N>& s)
	{
		double sum1 = 0;
		for (unsigned int i = 0; i < N; i++) {
			double sum2 = 0;
			for (unsigned int j = 0; j < N; j++) sum2 += s(i, j) * v(j);
			sum1 += sum2 * v(i);
		}
		return sum1;
	}
	//
	// s += alpha*v*v' (TMatrixTSym::Rank1Update)
	template <unsigned int N>
	void rank1Update(SMatrix<double, N, N>& s, const SVector<double, N>& v, double alpha)
	{
		for (unsigned int i = 0; i < N; i++) {
			const double tmp = alpha * v(i);
			for (unsigned int j = i; j < N; j++) {
				if (j > i) s(j, i) += tmp * v(j);
				s(i, j) += tmp * v(j);
			}
		}
	}
	//
	// m*v (TVectorT Add(target, 1, m, v) on a zero target)
	template <unsigned int N, unsigned int K>
	SVector<double, N> mulVec(const SMatrix<double, N, K>& m, const SVector<double, K>& v)
	{
		SVector<double, N> t;
		for (unsigned int i = 0; i < N; i++) {
			double sum = 0;
			for (unsigned int k = 0; k < K; k++) sum += v(k) * m(i, k);
			t(i) = 0.0;
			t(i) += sum;
		}
		return t;
	}
	//
	// a.b (TVectorT Dot)
	template <unsigned int N>
	double dot(const SVector<double, N>& a, const SVector<double, N>& b)
	{
		double sum = 0.0;
		for (unsigned int i = 0; i < N; i++) sum += a(i) * b(i);
		return sum;
	}
	//
	// Normalization matrix of TrkUtil::RegInv
	template <unsigned int N>
	SMatrix<double, N, N> regInvNorm(const SMatrix<double, N, N>& m)
	{
		SMatrix<double, N, N> d;
		for (unsigned int i = 0; i < N; i++) {
			if (m(i, i) != 0.0) d(i, i) = 1. / TMath::Sqrt(TMath::Abs(m(i, i)));
			else d(i, i) = 1.0;
		}
		return d;
	}
	//
	// TrkUtil::RegInv for N = 2
	M22 regInv(const M22& m)
	{
		const M22 d = regInvNorm(m);
		const M22 r = similarity(d, m);
		M22 rinv;
		Double_t det = r(0, 0) * r(1, 1) - r(0, 1) * r(1, 0);
		if (det == 0) {
			std::cout << "TrkUtil::RegInv: null determinant for N = 2" << std::endl;
		} else {
			rinv(0, 0) = r(1, 1);
			rinv(0, 1) = -r(0, 1);
			rinv(1, 0) = rinv(0, 1);
			rinv(1, 1) = r(0, 0);
			rinv *= 1. / det;
		}
		return similarity(d, rinv);
	}
	//
	// TrkUtil::RegInv for N = 3
	M33 regInv(const M33& m)
	{
		const M33 d = regInvNorm(m);
		const M33 r = similarity(d, m);
		M33 rinv;
		M22 q2 = r.Sub<M22>(0, 0);
		V2 p;
		for (unsigned int i = 0; i < 2; i++) p(i) = r(2, i);
		Double_t q = r(2, 2);
		M22 a;
		if (TMath::Abs(q) > 1.0e-15) {
			M22 ainv;
			rank1Update(ainv, p, -1.0 / q);
			ainv += q2;
			a = regInv(ainv);
			V2 b = (-1.0 / q) * mulVec(a, p);
			for (unsigned int i = 0; i < 2; i++) {
				rinv(2, i) = b(i);
				rinv(i, 2) = b(i);
			}
			Double_t pdotb = 0.;
			for (unsigned int i = 0; i < 2; i++) pdotb += p(i) * b(i);
			rinv(2, 2) = (1.0 - pdotb) / q;
		} else {
			M22 qinv = regInv(q2);
			Double_t aa = similarity(p, qinv);
			rinv(2, 2) = -1.0 / aa;
			V2 b = (1.0 / aa) * mulVec(qinv, p);
			for (unsigned int i = 0; i < 2; i++) {
				rinv(2, i) = b(i);
				rinv(i, 2) = b(i);
			}
			rank1Update(a, p, -1 / aa);
			a += q2;
			a = similarity(qinv, a);
		}
		rinv.Place_at(a, 0, 0);
		return similarity(d, rinv);
	}
	//
	// Conversions from/to TMatrixD/TVectorD
	template <unsigned int N>
	SVector<double, N> toS(const TVectorD& v)
	{
		SVector<double, N> s;
		for (unsigned int i = 0; i < N; i++) s(i) = v(i);
		return s;
	}
	template <unsigned int N, unsigned int M, class T>
	SMatrix<double, N, M> toS(const T& m)
	{
		SMatrix<double, N, M> s;
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = 0; j < M; j++) s(i, j) = m(i, j);
		return s;
	}
	template <unsigned int N>
	TVectorD toT(const SVector<double, N>& s)
	{
		TVectorD v(N);
		for (unsigned int i = 0; i < N; i++) v(i) = s(i);
		return v;
	}
	template <unsigned int N, unsigned int M>
	TMatrixD toTMatrix(const SMatrix<double, N, M>& s)
	{
		TMatrixD m(N, M);
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = 0; j < M; j++) m(i, j) = s(i, j);
		return m;
	}
	template <unsigned int N>
	TMatrixDSym toTSym(const SMatrix<double, N, N>& s)
	{
		TMatrixDSym m(N);	// note: TMatrixDSym(a, b) would mean row bounds a..b
		for (unsigned int i = 0; i < N; i++)
			for (unsigned int j = 0; j < N; j++) m(i, j) = s(i, j);
		return m;
	}
	//
	// Charged track position and derivatives at phase s
	// (TrkUtil::Xtrack, derXdPar, derXds)
	V3 xTrackS(const V5& par, Double_t s)
	{
		Double_t D = par(0);
		Double_t p0 = par(1);
		Double_t C = par(2);
		Double_t z0 = par(3);
		Double_t ct = par(4);
		V3 x;
		x(0) = -D * TMath::Sin(p0) + (TMath::Sin(s + p0) - TMath::Sin(p0)) / (2 * C);
		x(1) =  D * TMath::Cos(p0) - (TMath::Cos(s + p0) - TMath::Cos(p0)) / (2 * C);
		x(2) = z0 + ct * s / (2 * C);
		return x;
	}
	M35 derXdParS(const V5& par, Double_t s)
	{
		M35 dxdp;
		Double_t D = par(0);
		Double_t p0 = par(1);
		Double_t C = par(2);
		Double_t ct = par(4);
		dxdp(0, 0) = -TMath::Sin(p0);
		dxdp(1, 0) =  TMath::Cos(p0);
		dxdp(2, 0) = 0.;
		dxdp(0, 1) = -D * TMath::Cos(p0) + (TMath::Cos(s + p0) - TMath::Cos(p0)) / (2 * C);
		dxdp(1, 1) = -D * TMath::Sin(p0) + (TMath::Sin(s + p0) - TMath::Sin(p0)) / (2 * C);
		dxdp(2, 1) = 0;
		dxdp(0, 2) = -(TMath::Sin(s + p0) - TMath::Sin(p0)) / (2 * C * C);
		dxdp(1, 2) =  (TMath::Cos(s + p0) - TMath::Cos(p0)) / (2 * C * C);
		dxdp(2, 2) = -ct * s / (2 * C * C);
		dxdp(0, 3) = 0;
		dxdp(1, 3) = 0;
		dxdp(2, 3) = 1.;
		dxdp(0, 4) = 0;
		dxdp(1, 4) = 0;
		dxdp(2, 4) = s / (2 * C);
		return dxdp;
	}
	V3 derXdsS(const V5& par, Double_t s)
	{
		Double_t p0 = par(1);
		Double_t C = par(2);
		Double_t ct = par(4);
		V3 dxds;
		dxds(0) = TMath::Cos(s + p0) / (2 * C);
		dxds(1) = TMath::Sin(s + p0) / (2 * C);
		dxds(2) = ct / (2 * C);
		return dxds;
	}
	//
	// VertexFit::ProjectedWeight with fixed-size matrices (same operations
	// in the same order): D = U (U'VU)^-1 U' and g = (1 - D V) a / (a'a),
	// with U a 3x2 orthonormal basis perpendicular to a
	void projectedWeight(const M33& V, const V3& a, M33& D, V3& g)
	{
		const Double_t a2 = dot(a, a);
		V3 n = a;
		n *= 1.0 / TMath::Sqrt(a2);			// unit vector along a
		//
		// Orthonormal basis (u1, u2) perpendicular to n
		unsigned int k = 0;				// axis least aligned with n
		for (unsigned int i = 1; i < 3; i++) if (TMath::Abs(n(i)) < TMath::Abs(n(k))) k = i;
		V3 u1;
		u1(k) = 1.0;
		u1 -= dot(u1, n) * n;
		u1 *= 1.0 / TMath::Sqrt(dot(u1, u1));
		V3 u2;						// u2 = n x u1
		u2(0) = n(1) * u1(2) - n(2) * u1(1);
		u2(1) = n(2) * u1(0) - n(0) * u1(2);
		u2(2) = n(0) * u1(1) - n(1) * u1(0);
		M23 Ut;
		for (unsigned int i = 0; i < 3; i++) {
			Ut(0, i) = u1(i);
			Ut(1, i) = u2(i);
		}
		const M32 U = ROOT::Math::Transpose(Ut);
		//
		const M22 V2 = similarity(Ut, V);		// U'VU (2x2)
		const M22 V2inv = regInv(V2);
		D = similarity(U, V2inv);			// U (U'VU)^-1 U' (3x3)
		//
		g = a - mulVec(D, mulVec(V, a));
		g *= 1.0 / a2;					// (1 - D V) a / (a'a)
	}
	//
	// Per-track quantities of one fit iteration (as in UpdateTrkArrays)
	struct TrkWork {
		V3 x0;		// track position at phase
		V3 d;		// x-shift
		V3 g;		// W a/(a'Wa), computed without W
		M35 A;		// dx/dpar
		M33 Winv;	// ACA'
		M33 D;		// W - W a a' W/(a'Wa), computed without W
	};
}
//
// Constructors
//
//
// Empty construction (to be used when adding tracks later with AddTrk() )
VertexFit::VertexFit()
{
	fNtr = 0;
	fRstart = -1.0;
	fVtxDone = kFALSE;
	fVtxCst = kFALSE;
	fxCst.ResizeTo(3);
	fCovCst.ResizeTo(3, 3);
	fCovCstInv.ResizeTo(3, 3);
	fXv.ResizeTo(3);
	fcovXv.ResizeTo(3, 3);
}
//
// Build from list of parameters and covariances
VertexFit::VertexFit(Int_t Ntr, TVectorD** trkPar, TMatrixDSym** trkCov)
{
	fNtr = Ntr;
	fRstart = -1.0;
	fVtxDone = kFALSE;
	fVtxCst = kFALSE;
	fxCst.ResizeTo(3);
	fCovCst.ResizeTo(3, 3);
	fCovCstInv.ResizeTo(3, 3);
	fXv.ResizeTo(3);
	fcovXv.ResizeTo(3, 3);
	//
	Bool_t Charged = kTRUE;
	for (Int_t i = 0; i < fNtr; i++)
	{
		fPar.push_back(new TVectorD(*trkPar[i]));
		fParNew.push_back(new TVectorD(*trkPar[i]));
		fCov.push_back(new TMatrixDSym(*trkCov[i]));
		fCovNew.push_back(new TMatrixDSym(*trkCov[i]));
		fCharged.push_back(Charged);
	}
	fChi2List.ResizeTo(fNtr);
	//
}
//
// Build from list of parameters and covariances with charge tag
VertexFit::VertexFit(Int_t Ntr, TVectorD** trkPar, TMatrixDSym** trkCov, Bool_t* Charged)
{
	fNtr = Ntr;
	fRstart = -1.0;
	fVtxDone = kFALSE;
	fVtxCst = kFALSE;
	fxCst.ResizeTo(3);
	fCovCst.ResizeTo(3, 3);
	fCovCstInv.ResizeTo(3, 3);
	fXv.ResizeTo(3);
	fcovXv.ResizeTo(3, 3);
	//
	for (Int_t i = 0; i < fNtr; i++)
	{
		fPar.push_back(new TVectorD(*trkPar[i]));
		fParNew.push_back(new TVectorD(*trkPar[i]));
		fCov.push_back(new TMatrixDSym(*trkCov[i]));
		fCovNew.push_back(new TMatrixDSym(*trkCov[i]));
		fCharged.push_back(Charged[i]);
	}
	fChi2List.ResizeTo(fNtr);
	//
}
//
// Build from ObsTrk list of tracks
VertexFit::VertexFit(Int_t Ntr, ObsTrk** track)
{
	fNtr = Ntr;
	fRstart = -1.0;
	fVtxDone = kFALSE;
	fVtxCst = kFALSE;
	fxCst.ResizeTo(3);
	fCovCst.ResizeTo(3, 3);
	fCovCstInv.ResizeTo(3, 3);
	fXv.ResizeTo(3);
	fcovXv.ResizeTo(3, 3);
	//
	fChi2List.ResizeTo(fNtr);
	Bool_t Charged = kTRUE;
	for (Int_t i = 0; i < fNtr; i++)
	{
		fPar.push_back(new TVectorD(track[i]->GetObsPar()));
		fParNew.push_back(new TVectorD(track[i]->GetObsPar()));
		fCov.push_back(new TMatrixDSym(track[i]->GetCov()));
		fCovNew.push_back(new TMatrixDSym(track[i]->GetCov()));
		fCharged.push_back(Charged);
	}
}
//
// Destructor
//
void VertexFit::ResetWrkArrays()
{
	Int_t N = (Int_t)fdi.size();
	if(N > 0){
		for (Int_t i = 0; i < N; i++)
		{
			if (fx0i[i])  { fx0i[i]->Clear();	delete fx0i[i]; }
			if (fdi[i])   { fdi[i]->Clear();	delete fdi[i]; }
			if (fAti[i])  { fAti[i]->Clear();	delete fAti[i]; }
			if (fDi[i])   { fDi[i]->Clear();	delete fDi[i]; }
			if (fgi[i])   { fgi[i]->Clear();	delete fgi[i]; }
			if (fWinvi[i]){ fWinvi[i]->Clear();     delete fWinvi[i]; }
		}
		fx0i.clear();
		fdi.clear();
		fAti.clear();
		fDi.clear();
		fgi.clear();
		fWinvi.clear();
	}
	fCachedDm1.reset();
	resetCachedResults();
}
VertexFit::~VertexFit()
{	
	fxCst.Clear();		
	fCovCst.Clear();
	fCovCstInv.Clear();
	fXv.Clear();		
	fcovXv.Clear();		
	fChi2List.Clear();
	//
	for (Int_t i = 0; i < fNtr; i++)
	{
		fPar[i]->Clear();	delete fPar[i];
		fParNew[i]->Clear();	delete fParNew[i];
		fCov[i]->Clear();	delete fCov[i];
		fCovNew[i]->Clear();	delete fCovNew[i];
	}	
	fPar.clear();
	fParNew.clear();
	fCov.clear();
	fCovNew.clear();		
	//
	ResetWrkArrays();
	ffi.clear();	
	fCharged.clear();
	fNtr = 0;
}
//
//
//
TVectorD VertexFit::Fill_x0(TVectorD par)
{
	//
	// Calculate track 3D position at R = |D| (minimum approach to z-axis)
	//
	TVectorD x0(3);
	//
	// Decode input arrays
	//
	Double_t D = par(0);
	Double_t p0 = par(1);
	//Double_t C = par(2);
	Double_t z0 = par(3);
	//Double_t ct = par(4);
	//
	x0(0) = -D * TMath::Sin(p0);
	x0(1) = D * TMath::Cos(p0);
	x0(2) = z0;
	//
	return x0;
}
//
TVectorD VertexFit::Fill_x(TVectorD par, Double_t phi, Bool_t Charged)
{
	//
	// Calculate track 3D position for a given phase, phi
	//
	TVectorD x(3);
	TVector3 xt;
	if(Charged) xt = Xtrack(par, phi);
	else        xt = Xtrack_N(par,phi);
	for(Int_t i = 0; i<3; i++)x(i) = xt(i);
//
	return x;
}
//
void VertexFit::UpdateTrkArrays(Int_t i)
{
	//
	// Get track parameters, covariance and phase
	Double_t fs = ffi[i];			// Get phase
	const TVectorD& par = *fParNew[i];
	const TMatrixDSym& Cov = *fCov[i];
	//
	// Fill all track related work arrays arrays
	TMatrixD A(3,5);				// A = dx/da = derivatives wrt track parameters
	if(fCharged[i]) A = derXdPar(par, fs);	
	else	        A = derXdPar_N(par, fs);
	TMatrixDSym Winv = Cov;				
	Winv.Similarity(A);			// W^-1 = A*C*A'

	fAti.push_back(new TMatrixD(TMatrixD::kTransposed, A));	// Store A' (A transposed)
	fWinvi.push_back(new TMatrixDSym(Winv));	// Store W^-1 matrix
	//
	TVectorD xs = Fill_x(par, fs, fCharged[i]);
	fx0i.push_back(new TVectorD(xs));			// Start helix position
	// 
	TVectorD di = A * (par - *fPar[i]);			// x-shift
	fdi.push_back(new TVectorD(di));			// Store x-shift	
	//
	TVectorD a(3);						// a = dx/ds = derivatives wrt phase
	if(fCharged[i]) a = derXds(par, fs);	
	else 		a = derXds_N(par, fs);	
	//
	// Build D matrix and phase gradient
	TMatrixDSym Ds(3);
	TVectorD g(3);
	ProjectedWeight(Winv, a, Ds, g);
	fDi.push_back(new TMatrixDSym(Ds));			// Store D matrix
	fgi.push_back(new TVectorD(g));				// Store g = W a/(a'Wa)
}
//
// Weight matrix of a track point projected perpendicular to the track:
//
//	D = W - W a a' W / (a'Wa)	and	g = W a / (a'Wa),	with W = V^-1,
//
// for the position covariance V of the point and the track direction a.
//
// V has almost no spread along a (condition numbers of 1e7 are typical, up to
// 1e16), so W is dominated by that direction and computing D as written
// subtracts nearly equal large numbers: D loses about log10(cond(V)) digits, and
// the chi2 and phases computed from it are correspondingly noisy (seen as fits
// that hop around near the minimum without meeting the convergence criterion).
// Both are computed here without forming W, using the exact identities
//
//	D = U (U'VU)^-1 U'	and	g = (1 - D V) a / (a'a),
//
// where U is a 3x2 orthonormal basis perpendicular to a; only the 2x2 matrix
// U'VU, which does not contain the poorly measured direction, is inverted.
//
void VertexFit::ProjectedWeight(const TMatrixDSym& V, const TVectorD& a,
	TMatrixDSym& D, TVectorD& g)
{
	Double_t a2 = Dot(a, a);
	TVectorD n = a;
	n *= 1.0 / TMath::Sqrt(a2);				// unit vector along a
	//
	// Orthonormal basis (u1, u2) perpendicular to n
	Int_t k = 0;						// axis least aligned with n
	for (Int_t i = 1; i < 3; i++) if (TMath::Abs(n(i)) < TMath::Abs(n(k))) k = i;
	TVectorD u1(3);
	u1(k) = 1.0;
	u1 -= Dot(u1, n) * n;
	u1 *= 1.0 / TMath::Sqrt(Dot(u1, u1));
	TVectorD u2(3);						// u2 = n x u1
	u2(0) = n(1) * u1(2) - n(2) * u1(1);
	u2(1) = n(2) * u1(0) - n(0) * u1(2);
	u2(2) = n(0) * u1(1) - n(1) * u1(0);
	TMatrixD U(3, 2);
	for (Int_t i = 0; i < 3; i++) {
		U(i, 0) = u1(i);
		U(i, 1) = u2(i);
	}
	//
	TMatrixDSym V2 = V;
	V2.SimilarityT(U);					// U'VU (2x2)
	TMatrixDSym V2inv = RegInv(V2);
	D = V2inv.Similarity(U);				// U (U'VU)^-1 U' (3x3)
	//
	g = a - D * (V * a);
	g *= 1.0 / a2;						// (1 - D V) a / (a'a)
}
//
void VertexFit::VtxFitNoSteer()
{
	//
	// Initialize
	std::vector<V3> x0i(fNtr);		// Tracks at ma
	std::vector<M33> Di(fNtr);		// Ci^-1 projected perpendicular to ni
	std::vector<V3> wi(fNtr);		// Ci^-1 ni / (ni' Ci^-1 ni)
	std::vector<Double_t> s_in(fNtr);	// Starting phase
	//
	// Track loop
	for (Int_t i = 0; i < fNtr; i++)
	{
		V5 par = toS<5>(*fPar[i]);
		M55 Cov = toS<5, 5>(*fCov[i]);
		Double_t s = 0.;
		//
		// Case when starting radius is provided
		if(fRstart > TMath::Abs(par(0))){
			if(fCharged[i])s = 2.*TMath::ASin(par(2)*TMath::Sqrt((fRstart*fRstart-par(0)*par(0))/(1.+2.*par(2)*par(0))));
			else s = TMath::Sqrt(fRstart*fRstart-par(0)*par(0));
		}
		M35 A;
		V3 ni;					// Track derivative wrt phase
		if(fCharged[i]){
			x0i[i] = xTrackS(par, s);
			ni = derXdsS(par, s);
			A = derXdParS(par, s);
		}
		else{
			TVectorD parT = toT(par);
			x0i[i] = toS<3>(Fill_x(parT, s, kFALSE));
			ni = toS<3>(derXds_N(parT, s));
			A = toS<3, 5>(derXdPar_N(parT, s));
		}
		const M33 Ci = similarity(A, Cov);	// Position error matrix at fixed phase
		projectedWeight(Ci, ni, Di[i], wi[i]);
		s_in[i] = s;
	}
	//
	// Get fit vertex
	M33 D;
	V3 Dx;
	for (Int_t i = 0; i < fNtr; i++)
	{
		D += Di[i];
		Dx += mulVec(Di[i], x0i[i]);
	}
	if(fVtxCst){
		M33 CstInv = toS<3, 3>(fCovCstInv);
		D  += CstInv;
		Dx += mulVec(CstInv, toS<3>(fxCst));
	}
	V3 xv = mulVec(regInv(D), Dx);
	for (Int_t k = 0; k < 3; k++) fXv(k) = xv(k);
	//
	// Get fit phases
	for (Int_t i = 0; i < fNtr; i++){
		Double_t si = dot(wi[i], V3(xv - x0i[i]));
		ffi.push_back(si+s_in[i]);
	}
}
//
void  VertexFit::VertexFitter()
{
	if (fNtr < 2 && !fVtxCst){
		std::cout << "VertexFit::VertexFitter - Method called with less than 2 tracks - Aborting " << std::endl;
		std::exit(1);
	}
	//
	// Vertex fit
	//
	// The iterations use fixed-size matrices; the TMatrix work arrays used by
	// the covariance methods (GetNewCov, DaiDa0k, ...) are filled once at the
	// end from the last iteration, as UpdateTrkArrays would have left them.
	//
	// Initial variable definitions
	V3 x;
	M33 covX;
	Double_t Chi2 = 0;
	//
	VtxFitNoSteer();	// Fast vertex finder on first pass (set ffi and fXv)
	V3 x0 = toS<3>(fXv);
	//
	// Fixed-size copies of the inputs
	std::vector<V5> par0(fNtr), parNew(fNtr);
	std::vector<M55> cov(fNtr);
	for (Int_t i = 0; i < fNtr; i++){
		par0[i] = toS<5>(*fPar[i]);
		parNew[i] = toS<5>(*fParNew[i]);
		cov[i] = toS<5, 5>(*fCov[i]);
	}
	M33 CstInv;
	V3 xCst;
	if (fVtxCst) {
		CstInv = toS<3, 3>(fCovCstInv);
		xCst = toS<3>(fxCst);
	}
	std::vector<TrkWork> wrk(fNtr);
	//
	// Iteration properties
	//
	Int_t Ntry = 0;
	Int_t TryMax = 100;
	Double_t eps = 1.0e-12; // vertex stability
	Double_t epsi = 1000.;
	//
	// Iteration loop
	while (epsi > eps && Ntry < TryMax)		// Iterate until found vertex is stable
	{
		//
		// Initialize arrays
		V3 cterm; M33 H; M33 DW1D;
		//
		// Start loop on tracks
		for (Int_t i = 0; i < fNtr; i++)
		{
			//
			// Update track related arrays (as in UpdateTrkArrays)
			TrkWork& w = wrk[i];
			Double_t fs = ffi[i];			// Get phase
			const V5& par = parNew[i];
			V3 a;
			if(fCharged[i]){
				w.A = derXdParS(par, fs);		// A = dx/da = derivatives wrt track parameters
				w.x0 = xTrackS(par, fs);		// Start helix position
				a = derXdsS(par, fs);			// a = dx/ds = derivatives wrt phase
			}
			else{
				TVectorD parT = toT(par);
				w.A = toS<3, 5>(derXdPar_N(parT, fs));
				w.x0 = toS<3>(Fill_x(parT, fs, kFALSE));
				a = toS<3>(derXds_N(parT, fs));
			}
			w.Winv = similarity(w.A, cov[i]);		// W^-1 = A*C*A'
			w.d = mulVec(w.A, V5(par - par0[i]));		// x-shift
			projectedWeight(w.Winv, a, w.D, w.g);		// D matrix and phase gradient
			//
			M33 DsW1Ds = similarity(w.D, w.Winv);	// Service matrix to calculate covX
			//
			// Update global arrays
			DW1D += DsW1Ds;
			// Update hessian
			H += w.D;
			// update constant term
			V3 xs = w.x0 - w.d;
			cterm += mulVec(w.D, xs);
		}				// End loop on tracks
		//
		// Some additions in case of external constraints
		if (fVtxCst) {
			H += CstInv;
			cterm += mulVec(CstInv, xCst);
			DW1D += CstInv;
		}
		//
		// update vertex position
		M33 H1 = regInv(H);
		x = mulVec(H1, cterm);
		//
		// Update vertex covariance
		covX = similarity(H1, DW1D);
		//
		// Update phases and chi^2
		Chi2 = 0.0;
		for (Int_t i = 0; i < fNtr; i++)
		{
			const TrkWork& w = wrk[i];
			V3 lambda = mulVec(w.D, V3(w.x0 - x - w.d));
			fChi2List(i) = similarity(lambda, w.Winv);
			Chi2 += fChi2List(i);
			ffi[i] += dot(w.g, V3(x - w.x0 + w.d));
			M53 At = ROOT::Math::Transpose(w.A);
			parNew[i] = par0[i] - mulVec(mult(cov[i], At), lambda);
		}
		//
		// Add external constraint to Chi2
		if (fVtxCst) Chi2 += similarity(V3(x - xCst), CstInv);
		//
		V3 dx = x - x0;
		x0 = x;
		// update vertex stability
		M33 Hess = regInv(covX);
		epsi = similarity(dx, Hess);
		Ntry++;
	}		// end of iteration loop
	//
	// Store results
	for (Int_t k = 0; k < 3; k++) fXv(k) = x(k);		// Vertex position
	fcovXv = toTSym(covX);			// Vertex covariance
	fChi2 = Chi2;				// Vertex fit Chi2
	for (Int_t i = 0; i < fNtr; i++)
	{
		if ( fParNew[i] ) delete fParNew[i];
		fParNew[i] = new TVectorD(toT(parNew[i]));	// Updated track parameters
	}
	//
	// Keep the track work arrays of the last iteration, used by the
	// covariance methods (GetNewCov, DaiDa0k, ...)
	ResetWrkArrays();
	for (Int_t i = 0; i < fNtr; i++)
	{
		const TrkWork& w = wrk[i];
		fAti.push_back(new TMatrixD(TMatrixD::kTransposed, toTMatrix(w.A)));
		fWinvi.push_back(new TMatrixDSym(toTSym(w.Winv)));
		fx0i.push_back(new TVectorD(toT(w.x0)));
		fdi.push_back(new TVectorD(toT(w.d)));
		fDi.push_back(new TMatrixDSym(toTSym(w.D)));
		fgi.push_back(new TVectorD(toT(w.g)));
	}
	//
	// Note: the updated track covariances are not stored here. fCovNew is
	// never read, and GetNewCov(i) recomputes them on request, so computing
	// them after every fit (O(Ntr^2) 5x5 products) was wasted work, e.g. for
	// iterative track rejection that only needs the chi2 list.
	//
	fVtxDone = kTRUE;		// Set fit completion flag
}
//
// Return fit vertex
TVectorD VertexFit::GetVtx()
{
	if (!fVtxDone) VertexFitter();
	return fXv;
}
//
// Return fit vertex covariance
TMatrixDSym VertexFit::GetVtxCov()
{
	if (!fVtxDone) VertexFitter();
	return fcovXv;
}
//
// Return fit vertex chi2
Double_t VertexFit::GetVtxChi2()
{
	if (!fVtxDone) VertexFitter();
	return fChi2;
}
//
// Return array of chi2 contributions from each track
TVectorD VertexFit::GetVtxChi2List()
{
	if (!fVtxDone) VertexFitter();
	return fChi2List;
}
//
// Derivative of phases wrt initial track arameters
//
const TVectorD & VertexFit::DsiDa0k(Int_t i, Int_t k)
{
	std::size_t index = flattenIndex(i,k);
	if (fCachedDsiDa0k.at(index)){
		return *fCachedDsiDa0k.at(index);
	}
	// Unit 3x3 matrix
	static const TMatrixD M3(3, 3);
	TMatrixD Ui3(TMatrixD::kUnit, M3);
	if(i != k) Ui3.Zero();	
	//

	
	const TMatrixDSym& Dm1 = getDm1();
	// Other input variables
	TMatrixD Akt = *fAti[k];
	TMatrixD Dk  = *fDi[k];
	// final formula: A_k' (D_k Dm1 - 1) W_i a_i / (a_i' W_i a_i)
	TMatrixD T = Akt*(Dk*Dm1-Ui3);
	TVectorD Sik = T*(*fgi[i]);
	//
	fCachedDsiDa0k.at(index) = std::make_shared<TVectorD>(Sik); 
	return *fCachedDsiDa0k.at(index);
}
//
// Correlation matrix of new track parameters
const TMatrixD & VertexFit::DaiDa0k(Int_t i, Int_t k)
{
	std::size_t index = flattenIndex(i,k);
	if (fCachedDaiDa0k.at(index)){
		return *fCachedDaiDa0k.at(index);
	}
	static const TMatrixD M3(3, 3);
	static const TMatrixD M5(5, 5);
	//

	const TMatrixDSym& Dm1 = getDm1();
	// Other useful matrices
	TMatrixD Ait = *fAti[i];
	TMatrixD Ai(TMatrixD::kTransposed, Ait);
	//
	TMatrixD Akt = *fAti[k];
	TMatrixD Ak(TMatrixD::kTransposed, Akt);
	// i
	TMatrixD Ui3(TMatrixD::kUnit, M3);
	TMatrixD Ui5(TMatrixD::kUnit, M5);
	if (k != i) {
		Ui3.Zero();
		Ui5.Zero();
	}
	TMatrixD Mi0 = (*fDi[i]) * (Ui3 - (Dm1 * (*fDi[k])));
	TMatrixD Mik = Ait * (Mi0 * Ak);
	TMatrixD Mi = Ui5 - (*fCov[i]) * Mik;
	fCachedDaiDa0k.at(index) = std::make_shared<TMatrixD>(Mi); 
	return *fCachedDaiDa0k.at(index);
}
TMatrixD VertexFit::GetNewCov(Int_t i, Int_t j)
{
	TMatrixD Cij(5,5); Cij.Zero();
	//
	// Main computation
	for(Int_t k=0; k<fNtr; k++){
		const TMatrixD & Mi = DaiDa0k(i, k);
		const TMatrixD & Mj = (i == j ? Mi : DaiDa0k(j, k));
		TMatrixD Mjt(TMatrixD::kTransposed,Mj);
		Cij += Mi*((*fCov[k])*Mjt);
	}
	//
	// If vertex constraint
	if(fVtxCst){
		//

		const TMatrixDSym& Dm1 = getDm1();
		TMatrixD Fi = (*fCov[i])*((*fAti[i])*((*fDi[i])*Dm1));
		TMatrixD Fj = (*fCov[j])*((*fAti[j])*((*fDi[j])*Dm1));
		TMatrixD Fjt(TMatrixD::kTransposed,Fj);
		Cij += Fi*(fCovCstInv*Fjt);
	}
	//
	return Cij;
}
//
// Just diagonal terms
TMatrixDSym VertexFit::GetNewCov(Int_t i)
{
	TMatrixD  Cov = GetNewCov(i,i);
	TMatrixDSym CovSym(5);
	for(Int_t k1=0; k1<5; k1++){
		for(Int_t k2=0; k2<5; k2++)CovSym(k1,k2) = 0.5*(Cov(k1,k2)+Cov(k2,k1));
	}
	//
	return CovSym;
}
//
// Correlation parameters vertex
TMatrixD VertexFit::GetNewCovXvPar(Int_t i)
{
	TMatrixD Cxp(3,5); Cxp.Zero();
	TMatrixD M3(3,3); 
	TMatrixD M5(5,5);
	//

	const TMatrixDSym& Dm1 = getDm1();
	// Other useful matrices
	//
	// Main computation
	for(Int_t k=0; k<fNtr; k++){	
/*	
		TMatrixD Akt = *fAti[k];
		TMatrixD Ak(TMatrixD::kTransposed,Akt);
		// i
		TMatrixD Ui3(TMatrixD::kUnit,M3);
		TMatrixD Ui5(TMatrixD::kUnit,M5);
		if(k != i){
			Ui3.Zero();
			Ui5.Zero();
		}	
		TMatrixD Mi0 = (*fDi[i])*(Ui3-(Dm1*(*fDi[k])));
		TMatrixD Mik = Ait*(Mi0*Ak);
		TMatrixD Mi = Ui5-(*fCov[i])*Mik;
		TMatrixD Mit(TMatrixD::kTransposed,Mi);
		Cxp += (*fDi[k])*(Ak*((*fCov[k])*Mit));
*/
	const TMatrixD & Mik = DaiDa0k(i, k);
	TMatrixD Mikt(TMatrixD::kTransposed, Mik);
	//std::cout<<"Mikt:"; Mikt.Print();
	TMatrixD Akt = *fAti[i];
	TMatrixD Ak(TMatrixD::kTransposed,Akt);
	//std::cout<<"Ak:"; Ak.Print();
	TMatrixDSym C0k = *fCov[k];
	//Cxp += (*fDi[k])*(Ak*(C0k*Mikt));
	TMatrixD XvAlf0k = GetDxvDpar0(k);
	Cxp += XvAlf0k*(C0k*Mikt);
	//std::cout<<"Cxp:"; Cxp.Print();
	}
	//
	if(fVtxCst){
		TMatrixD Fi = (*fCov[i])*((*fAti[i])*(*fDi[i]));
		TMatrixD Fit(TMatrixD::kTransposed, Fi);	
		Cxp += Dm1*(fCovCstInv*Fit);
	} 
	//Cxp = Dm1*Cxp;
	return Cxp;	
}
//
// Vertex derivative wrt starting paramenters
TMatrixD VertexFit::GetDxvDpar0(Int_t i)
{
	TMatrixD dXvDa0(3, 5); dXvDa0.Zero();	// Return matrix
	//

	const TMatrixDSym& Dm1 = getDm1();
	//
	// Other useful matrix
	TMatrixD Ait = *fAti[i];
	TMatrixD Ai(TMatrixD::kTransposed, Ait);
	//
	// Calculate result
	dXvDa0 = Dm1 * (*fDi[i] * Ai);
	//
	return dXvDa0;
}
//
// Handle tracks/constraints
void VertexFit::AddVtxConstraint(TVectorD xv, TMatrixDSym cov)	// Add gaussian vertex constraint
{
	//std::cout << "VertexFit::AddVtxConstraint: Not implemented yet" << std::endl;
	fVtxCst = kTRUE;				// Vertex constraint flag
	fxCst = xv;					// Constraint value
	fCovCst = cov;					// Constraint covariance
	fCovCstInv = cov;
	fCovCstInv.Invert();				// Its inverse
	fCachedDm1.reset();
	//
	// Set starting vertex as external constraint
	fXv = fxCst;
	fcovXv = fCovCst;
}
//
// Adding tracks one by one
void VertexFit::AddTrk(TVectorD *par, TMatrixDSym *Cov)			// Add track to input list
{
	fNtr++;
	fChi2List.ResizeTo(fNtr);	// Resize chi2 array
	fPar.push_back(par);			// add new track
	fCov.push_back(Cov);
	fParNew.push_back(par);			// add new track
	fCovNew.push_back(Cov);
	Bool_t Charged = kTRUE;
	fCharged.push_back(Charged);
	//
	// Reset previous vertex temp arrays
	ResetWrkArrays();
	ffi.clear();
	fVtxDone = kFALSE;			// Reset vertex done flag
}
//
// Adding tracks one by one with charge tag
void VertexFit::AddTrk(TVectorD *par, TMatrixDSym *Cov, Bool_t Charged)			// Add track to input list
{
	fNtr++;
	fChi2List.ResizeTo(fNtr);	// Resize chi2 array
	fPar.push_back(par);			// add new track
	fCov.push_back(Cov);
	fParNew.push_back(par);			// add new track
	fCovNew.push_back(Cov);
	fCharged.push_back(Charged);
	//
	// Reset previous vertex temp arrays
	ResetWrkArrays();
	ffi.clear();
	fVtxDone = kFALSE;			// Reset vertex done flag
}
//
// Removing tracks one by one
void VertexFit::RemoveTrk(Int_t iTrk)	// Remove iTrk track
{
	fNtr--;
	fChi2List.Clear();
	fChi2List.ResizeTo(fNtr);		// Resize chi2 array
	delete fPar[iTrk]; 
	fPar.erase(fPar.begin() + iTrk);		// Remove track
	delete fCov[iTrk]; 
	fCov.erase(fCov.begin() + iTrk);
	delete fParNew[iTrk]; 
	fParNew.erase(fParNew.begin() + iTrk);		// Remove track
	delete fCovNew[iTrk]; 
	fCovNew.erase(fCovNew.begin() + iTrk);
	fCharged.erase(fCharged.begin() + iTrk);
	//
	// Reset previous vertex temp arrays
	ResetWrkArrays();
	ffi.clear();
	fVtxDone = kFALSE;			// Reset vertex done flag
}

const TMatrixDSym & VertexFit::getDm1(){
	if (!fCachedDm1){
		TMatrixDSym D(3);	
		D.Zero();
		for (Int_t k = 0; k < fNtr; k++) D += *fDi[k];
		// if vertex constraint
		if(fVtxCst) D += fCovCstInv;
		fCachedDm1 = std::make_unique<TMatrixDSym>(RegInv(D));
	}
	return *fCachedDm1; 
}