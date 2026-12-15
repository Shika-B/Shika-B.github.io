+++
title = "Notes on OpenAI's Euclidean tensor theory"
date = "2026-12-15T13:15:57+01:00"

#
# description is optional
#
# description = "An optional description for SEO. If not provided, an automatically created summary will be used."

tags = ["Mathematics", "Computer Science", "Tensors", "Matrix Multiplication", "Complexity"]
+++

It's been a while since I've written anything here, so I forced myself to sit down and write this despite being rather busy. These are essentially my working notes, and I'm sure there are mistakes. Please point them out in the comments!

By now, pretty much everyone has heard about the absurd number of open problems OpenAI has been solving over the last few months. The mathematical community is practically drowning in proofs of long-standing conjectures.
Until recently, though, I had the impression (shared by quite a few mathematicians, I believe) that most of these proofs still lived inside the “convex hull” of known results and techniques.
OpenAI's new geometric theory of tensors, built on Strassen's 1988 framework, is the first time I genuinely felt we'd stepped outside that convex hull. Its recent arithmetization even more so. I couldn't tell you precisely why. I certainly haven't read all the proofs (or even all the statements), and I'd have a hard time articulating what makes a mathematical idea feel genuinely new to me. So I won't try. What I can do is walk you through the bits of this theory I've managed to understand, and hopefully convey some of what I find so exciting about it.

I think the best place to enter this theory is the matrix multiplication problem: finding the infimum $\omega$ of all exponents $\tau$ such that two $n \times n$ matrices can be multiplied in $O(n^{\tau})$ operations. For decades, a lot of people conjectured $\omega = 2$, while the best upper bounds humans could prove hovered somewhere around $2.37$. Recently, OpenAI released a pair of preprints claiming that $\omega = 9/4$ over every field, built on top of a framework they call *Euclidean geometry in the asymptotic spectrum of tensors*.

This post is an attempt to walk through that setup from scratch, starting from $2 \times 2$ matrices and ending with a proof using the geometric framework that $\omega \ge 2$ (and a glimpse as to how they extend that argument so that $9/4$ shows up). In particular, I will not discuss the upper bound on $\omega$, partly because I haven't understood it, and partly because I'm less interested in it. I will try to note explicitly when I sweep something nontrivial under the rug.

## Why $\omega < 3$?

The first reasonable question to ask is why $\omega$ is not just $3$, which is what the naive definition of matrix multiplication gives you. In 1969, Strassen showed that you can multiply two $2 \times 2$ matrices using only $7$ scalar multiplications instead of $8$.

{{< details title="Strassen's 7 products" >}}
Given two $2 \times 2$ matrices $A = \begin{pmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{pmatrix}$ and $B = \begin{pmatrix} b_{11} & b_{12} \\ b_{21} & b_{22} \end{pmatrix}$, form the seven products:
$$\begin{align*}
M_1 &= (a_{11} + a_{22})(b_{11} + b_{22}), \\
M_2 &= (a_{21} + a_{22})b_{11}, \\
M_3 &= a_{11}(b_{12} - b_{22}), \\
M_4 &= a_{22}(b_{21} - b_{11}), \\
M_5 &= (a_{11} + a_{12})b_{22}, \\
M_6 &= (a_{21} - a_{11})(b_{11} + b_{12}), \\
M_7 &= (a_{12} - a_{22})(b_{21} + b_{22}).
\end{align*}$$
Then the entries of $C = AB$ are linear combinations of these seven products alone:
$$\begin{align*}
c_{11} &= M_1 + M_4 - M_5 + M_7, & c_{12} &= M_3 + M_5, \\
c_{21} &= M_2 + M_4, & c_{22} &= M_1 - M_2 + M_3 + M_6.
\end{align*}$$
Notice that the identity never uses commutativity of the entries: it works identically if $a_{ij}$ and $b_{ij}$ are themselves matrices.
{{< /details >}}

Because the formula only relies on bilinear operations and never commutes entries, you can apply it recursively by splitting an $n \times n$ matrix into $2 \times 2$ blocks. More generally, if you can multiply two $u \times u$ matrices using $r$ bilinear multiplications (the additions get absorbed into the constant factor relative to the multiplications), block recursion computes an $n \times n$ product in $r^{\log_u n} = n^{\log_u r}$ multiplications, giving
$$\omega \leq \log_u r.$$
For Strassen's $2 \times 2$ identity, this immediately yields $\omega \leq \log_2 7 \approx 2.807$, a first non-trivial upper bound. Many subsequent improvements relied on refinements of similar ideas, and in 2025 we were at $\omega \leq 2.37134$. 

## Bilinear computations as 3-tensors

Strassen's algorithm, and bilinear complexity more generally, are cleaner to talk about once we break the artificial asymmetry between inputs and output. A bilinear map $(X, Y) \mapsto XY$ can just as well be packaged as a single $3$-tensor, and "running the computation" amounts to contracting against two of its coordinates. We make that precise: let $X$ be an $n \times m$ matrix and $Y$ be an $m \times \ell$ matrix (think of their entries $x_{ij}, y_{jk}$ as formal indeterminates, or as basis vectors of $\mathbb{F}^{n \times m}$ and $\mathbb{F}^{m \times \ell}$). The $3$-tensor encoding matrix multiplication is
$$\langle n, m, \ell \rangle := \sum_{i < n} \sum_{j < m} \sum_{k < \ell} x_{ij} y_{jk} z_{ik}.$$

Once you agree to speak in terms of tensors, this is the only reasonable thing you can write down: the coefficient of $z_{ik}$ is $\sum_{j < m} x_{ij} y_{jk}$, the $(i, k)$-entry of $XY$.

In this language, what we want is to bound the asymptotic **rank** of $\langle n, n, n \rangle$. Recall that the rank $R(T)$ of a tensor $T \in V_1 \otimes \dots \otimes V_k$ is the smallest integer $r$ such that $T$ can be written as a sum of $r$ elementary (rank-$1$) tensors:
$$T = \sum_{\ell = 1}^{r} v_\ell^{(1)} \otimes \dots \otimes v_\ell^{(k)}.$$
In computer science terms, each rank-$1$ summand corresponds to a single bilinear multiplication of linear forms in the inputs, so $R(\langle n, n, n \rangle)$ is the exact minimum number of bilinear multiplications needed to multiply two $n \times n$ matrices.

Bounding tensor rank sounds straightforward enough, except it is not at all. For matrices ($k = 2$), rank is a dream invariant: it is additive under direct sums, multiplicative under tensor (Kronecker) products, and monotone under linear maps. For tensors of order $k \ge 3$, all of that breaks. Tensor rank is not multiplicative under $\otimes$. In fact, it was a long standing conjecture of Strassen, disproved in 2018 by Yaroslav Shitov, that the rank was, at least, additive under $\oplus$. So, really, nothing works well. The natural reflex is to flatten a $3$-tensor back into a matrix and use ordinary matrix rank. That works, and it gives $\omega \ge 2$ (you need at least $n^2$ multiplications to multiply two $n \times n$ matrices), which is of course reasonable, but also fairly obvious. In fact, flattening methods provably cannot beat $\omega \ge 2$. And no other known method had improved on that either, which is part of the reason why people conjectured $\omega = 2$.

## Strassen's asymptotic spectrum

The machinery we describe here was laid down by Strassen in 1988.


First, we put a preorder on $k$-tensors. Given $T \in V_1 \otimes \dots \otimes V_k$ and $T' \in V'_1 \otimes \dots \otimes V'_k$, we write $T' \leq T$ (and say $T'$ is a *restriction* of $T$) if there exist $k$ linear maps $A_i : V_i \to V'_i$ such that
$$T' = (A_1 \otimes \dots \otimes A_k)(T).$$
Algorithmically, $T' \leq T$ means that computing $T'$ is no harder than computing $T$: you just apply free linear pre- and post-processing to each leg without adding any multiplications, so $R(T') \leq R(T)$. In particular, if we define the unit (diagonal) tensor of rank $r$ by
$$\langle r \rangle := \sum_{i = 1}^{r} e_i \otimes \dots \otimes e_i,$$
then $R(T) \leq r$ is equivalent to $T \leq \langle r \rangle$.

We can also combine two $k$-tensors $T \in V_1 \otimes \dots \otimes V_k$ and $T' \in V'_1 \otimes \dots \otimes V'_k$ into a new $k$-tensor via their direct sum
$$T \oplus T' \in (V_1 \oplus V'_1) \otimes \dots \otimes (V_k \oplus V'_k)$$
and their Kronecker product
$$T \otimes T' \in (V_1 \otimes V'_1) \otimes \dots \otimes (V_k \otimes V'_k),$$
obtained by pairing up corresponding leg. There is some ambiguity in the notation, as $T \otimes T'$ could also be understood as a $2k$-tensor, context should make things clear. For $k = 2$, this is just the usual Kronecker product of matrices, and for matrix multiplication, $\langle n, m, \ell \rangle \otimes \langle n', m', \ell' \rangle = \langle nn', mm', \ell\ell' \rangle$.

Strassen's insight was to pass to the *asymptotic* preorder:
$$T' \lesssim T \quad \Longleftrightarrow \quad (T')^{\otimes n} \leq T^{\otimes(n + o(n))} \quad \text{as } n \to \infty.$$

Now, for the geometers in the room: tensors equipped with $(\oplus, \otimes, \leq)$ form a preordered semiring[^1]. When handed a commutative (semi)ring, what is your immediate reflex? To look at its spectrum, of course. For the rest of you, the spectrum is the space of morphisms into a nice target, here $\mathbb{R}_{\ge 0}$. Turns out, it was also Strassen's reflex! 

> __Strassen's asymptotic spectrum $\Delta(\mathbb{F}, k)$__:
>
> The asymptotic spectrum $\Delta(\mathbb{F}, k)$ is the set of maps $\phi$ from $k$-tensors over $\mathbb{F}$ to $\mathbb{R}_{\ge 0}$ satisfying:
> - $\phi(T \oplus T') = \phi(T) + \phi(T')$,
> - $\phi(T \otimes T') = \phi(T)\,\phi(T')$,
> - $T' \leq T \implies \phi(T') \leq \phi(T)$,
> - $\phi(\langle r \rangle) = r$ for all $r \ge 1$.

Notice that these four axioms are literally the properties that ordinary matrix rank satisfies, so elements of $\Delta(\mathbb{F}, k)$ can be thought of as "generalized ranks".

{{< details title="Wait: why ≤ and not ≲ in the axioms?" >}}
Because multiplicativity makes them equivalent for $\phi$. Suppose $\phi$ is multiplicative under $\otimes$ and monotone under ordinary restriction $\leq$, and assume $T' \lesssim T$, i.e. $(T')^{\otimes n} \leq T^{\otimes(n + o(n))}$. Applying $\phi$ gives
$$\phi(T')^n = \phi\big((T')^{\otimes n}\big) \leq \phi\big(T^{\otimes(n + o(n))}\big) = \phi(T)^{n + o(n)}.$$
Taking $n$-th roots and letting $n \to \infty$ immediately gives $\phi(T') \leq \phi(T)$. So ordinary $\leq$ suffices to *define* $\Delta$, while $\lesssim$ is what $\Delta$ *characterizes* in the duality theorem below.
{{< /details >}}

Strassen's main theorem is a duality result: the asymptotic preorder, and therefore asymptotic rank, is completely controlled by the spectrum.

> __Strassen's duality theorem (1988)__:
>
> For any two $k$-tensors $T$ and $T'$,
> $$T' \lesssim T \quad \Longleftrightarrow \quad \forall \phi \in \Delta(\mathbb{F}, k),\; \phi(T') \leq \phi(T).$$
> In particular, the asymptotic rank $\underset{\sim}{R}(T) := \lim_{n \to \infty} R(T^{\otimes n})^{1/n}$ is given by
> $$\underset{\sim}{R}(T) = \max_{\phi \in \Delta(\mathbb{F}, k)} \phi(T).$$

Since $\underset{\sim}{R}(\langle n, n, n \rangle) = n^\omega$, getting non-trivial lower bounds on $\omega$ can be reduced to finding non-trivial elements $\phi \in \Delta(\mathbb{F}, k)$, points that aren't just repackaged matrix flattenings.

## Placing tensors in space (and a deliberate lie)

That sounds clean, except actually constructing non-trivial $\phi$'s in $\Delta(\mathbb{F}, 3)$ turned out to be painfully hard. For over thirty years, almost the only explicit points known over arbitrary fields were the trivial flattenings, and the few exceptions also gave $\phi(\langle n, n, n\rangle) = n^2$.

Note there is some structural awkwardness in the fixed-arity setup. When you actually run a bilinear algorithm or a block matrix product, you don't just have one $3$-tensor floating in isolation, as you have many sub-computations, intermediate matrices, and tensors of different orders and ranks glued together. The space of $\Delta(\mathbb{F}, k)$ does not allow us to track the rank of an intermediate $(k-1)$-tensor we'd compute along the way, or to keep track of which legs interact. OpenAI's move looks a little eccentric at first: fix an ambient set $X$, and index the legs of every tensor by finite subsets $S \subset X$.

> __Placed tensors ($X$-tensors)__:
>
> Fix a set $X$ (whose elements we call *sites*). An *$X$-tensor* over $\mathbb{F}$ is the data of a finite subset $S \subset X$, a finite-dimensional $\mathbb{F}$-vector space $V_x$ for each $x \in S$, and a tensor
> $$T \in \bigotimes_{x \in S} V_x.$$
> We also call $T$ an $(S, X)$-tensor, or simply an $S$-tensor when $X$ is clear.

This buys us two things:
1. If $S \subset S'$, any $S$-tensor is automatically an $S'$-tensor (just set $V_x = \mathbb{F}$ for $x \in S' \setminus S$).
2. The tensor product of an $S$-tensor $T$ and an $S'$-tensor $T'$ is an $(S \cup S')$-tensor (at any shared site $x \in S \cap S'$, the local vector space is simply $V_x \otimes V'_x$).

Look back at our matrix multiplication tensor $\langle n, n, n \rangle$ on three sites $\{x, y, z\}$:
$$\langle n, n, n \rangle_{\{x,y,z\}} = \sum_{i,j,k < n} (e_i \otimes e_j)^{(x)} \otimes (e_j \otimes e_k)^{(y)} \otimes (e_k \otimes e_i)^{(z)} = \langle n \rangle_{\{x,y\}} \otimes \langle n \rangle_{\{y,z\}} \otimes \langle n \rangle_{\{z,x\}}.$$
Each factor $\langle n \rangle_{\{u, v\}} = \sum_{i < n} e_i \otimes e_i$ is just the $n \times n$ identity matrix between sites $u$ and $v$. By our normalization axiom, $\phi(\langle n \rangle) = n$. So by multiplicativity, we should get
$$\phi(\langle n, n, n \rangle) = \phi(\langle n \rangle_{\{x,y\}})\,\phi(\langle n \rangle_{\{y,z\}})\,\phi(\langle n \rangle_{\{z,x\}}) =^? n \cdot n \cdot n = n^3.$$
For $n = 2$, I've just proved that multiplying two $2 \times 2$ matrices requires at least eight multiplications. Strassen would disagree.Where did I cheat?I silently assumed that a spectral point $\phi$ on $3$-tensors restricts *verbatim* (keeping the same normalization $\phi(\langle r \rangle) = r$) to a spectral point on $2$-tensors. There is no reason for that to hold, and as Strassen's $7 < 8$ just proved, it *cannot* hold. Different subsets $S \subset X$ live at different scales. This is a first hint of the geometry we will introduce.

## Spectral prices and emergent geometry

For any *fixed* finite $S \subset X$, the definition of $\Delta(\mathbb{F}, S)$ carries over unchanged from $\{1, \dots, k\}$ to $S$:
- $\phi_S(T \oplus T') = \phi_S(T) + \phi_S(T')$,
- $\phi_S(T \otimes T') = \phi_S(T)\,\phi_S(T')$,
- $T' \leq T \implies \phi_S(T') \leq \phi_S(T)$,
- $\phi_S(\langle r \rangle_S) = r$ for all $r \ge 1$.

To glue all of these together coherently across $X$ without triggering the $8 > 7$ clash, we stop demanding $\phi_{S'} = \phi_S$ and instead pass to **rescaled logarithms**—which turns multiplicativity under $\otimes$ into additivity, like a cost.

> __Spectral price on $X$__:
>
> A *spectral price* on $X$ is a map $p : \{\text{nonzero } X\text{-tensors}\} \to \mathbb{R}_{\ge 0}$ satisfying:
> 1. $p(T \otimes T') = p(T) + p(T')$,
> 2. $T' \leq T \implies p(T') \leq p(T)$,
> 3. For every finite $S \subset X$, if $c_S := p(\langle 2 \rangle_S) > 0$, then the rescaled map
>    $$\phi_S(T) := 2^{\,p(T) / c_S}$$
>    is an element of $\Delta(\mathbb{F}, S)$ (and if $c_S = 0$, then $p \equiv 0$ on $S$-tensors).

Equivalently (the extrinsic view), this is a family of spectral points $\phi_S \in \Delta(\mathbb{F}, S)$ together with weights $c_S \ge 0$ such that the rescaled costs $p_S(T) = c_S \log_2 \phi_S(T)$ agree whenever $S \subset S'$.

Now comes the part I find rather magical.. Define, for any $x, y \in X$,
$$d(x, y) := p(\langle 2 \rangle_{\{x, y\}}).$$
Then $d$ is automatically a pseudometric on $X$! Take the triangle inequality, for example: on $\{x, y, z\}$, the product $\langle 2 \rangle_{\{x, y\}} \otimes \langle 2 \rangle_{\{y, z\}}$ has two $\mathbb{F}^2$ legs sitting at site $y$. Applying the purely local contraction $e_i \otimes e_j \mapsto \delta_{ij}$ at site $y$ (and the identity at $x$ and $z$) leaves $\sum_i e_i \otimes e_i = \langle 2 \rangle_{\{x, z\}}$. Hence
$$\langle 2 \rangle_{\{x, z\}} \leq \langle 2 \rangle_{\{x, y\}} \otimes \langle 2 \rangle_{\{y, z\}}.$$
Applying Axioms 1 and 2 immediately gives
$$d(x, z) = p(\langle 2 \rangle_{\{x, z\}}) \leq p(\langle 2 \rangle_{\{x, y\}}) + p(\langle 2 \rangle_{\{y, z\}}) = d(x, y) + d(y, z).$$

Remember when we introduced $X$-tensors ? This is why. Axiom 1 does not even make sense if you cannot multiply an $S$-tensor by an $S'$-tensor to get an $(S \cup S')$-tensor. And, because we actually pinned the feet of every tensor to sites in a common space $X$, we can now track geometric distances as computations compose.

## Euclidean geometry in the asymptotic spectrum

At this point, we know that any spectral price $p$ induces a metric on $X$. The real theorem of OpenAI's November 2026 paper is that you can go the other way and realize **Euclidean geometry** inside the asymptotic spectrum.

> __Theorem (OpenAI, 2026)__:
>
> Over every field $\mathbb{F}$, there exists a spectral price $p$ on the Euclidean plane $X = \mathbb{R}^2$ (and more generally on any real Hilbert space $H$) such that:
> - for all $x, y \in \mathbb{R}^2$,
>   $$p(\langle 2 \rangle_{\{x, y\}}) = \|x - y\|_2,$$
> - for every finite subset $S \subset \mathbb{R}^2$,
>   $$p(\langle 2 \rangle_S) = \frac{1}{2}\,\mathrm{Per}\!\left(\mathrm{conv}(S)\right),$$
>   where $\mathrm{Per}(\mathrm{conv}(S))$ is the perimeter of the convex hull of $S$ (in a general real Hilbert space $H$, this generalizes to the normalized mean width of $\mathrm{conv}(S)$).

Stuff under the rug alert: the proof is quite involved. I've put my rough understanding of it in the spoiler below.”

{{< details title="What's under the rug: roughly how the proof works" >}}
The actual proof of the theorem has three main steps:
1. **$\mathrm{CAT}(0)$ completion:** Using four-point / quadrilateral inequalities forced by the spectral price axioms, any spectral space embeds isometrically into a complete geodesic $\mathrm{CAT}(0)$ space (a space of non-positive curvature in the sense of Alexandrov).
2. **Existence of 2D Euclidean flats:** A $\mathrm{CAT}(0)$ space could be a 1D tree (which would just recover flattenings). They use some kind of ultralimit argument to find one that actually has some 2D geometry in it and build on that.
3. **Convex rigidity:** Once you have a convex Euclidean chart where $p(\langle 2 \rangle_{\{x, y\}}) = \|x - y\|_2$ and diagonal prices are jointly convex, convex geometry forces $p(\langle 2 \rangle_S)$ to equal the normalized mean width of $\mathrm{conv}(S)$ (half the perimeter in 2D).
{{< /details >}}

## Turning geometry into lower bounds

Let's finally get back to matrix multiplication. A bilinear algorithm computing $\langle n, n, n \rangle$ gives a restriction $\langle n, n, n \rangle \leq T_{\mathrm{algo}}$, where $T_{\mathrm{algo}}$ encodes the computation. If we can place the sites in the geometric space and evaluate $p$ on both sides so that it yields a contradiction, we're done. Doing that for the lower bound of $9/4$ is quite involved, so let's do an elementary sanity check first: showing that $\omega \ge 2$ purely geometrically.

Suppose $R(\langle n, n, n \rangle) \leq r$, i.e. $\langle n, n, n \rangle_{\{x,y,z\}} \leq \langle r \rangle_{\{x,y,z\}}$. Place $x, y, z \in \mathbb{R}^2$ at the vertices of an equilateral triangle of side length $1$, and apply our Euclidean spectral price $p$:
- On the left-hand side, by factorization and Axiom 1,
  $$p(\langle n, n, n \rangle_{\{x,y,z\}}) = p(\langle n \rangle_{\{x,y\}}) + p(\langle n \rangle_{\{y,z\}}) + p(\langle n \rangle_{\{z,x\}}) = (1 + 1 + 1)\log_2 n = 3\log_2 n.$$
- On the right-hand side, Axiom 3 gives $p(\langle r \rangle_{\{x,y,z\}}) = c_{\{x,y,z\}}\log_2 r$, and the theorem gives $c_{\{x,y,z\}} = \frac{1}{2}\mathrm{Per}(\triangle xyz) = \frac{3}{2}$, so
  $$p(\langle r \rangle_{\{x,y,z\}}) = \frac{3}{2}\log_2 r.$$

By monotonicity (Axiom 2),
$$3\log_2 n \leq \frac{3}{2}\log_2 r,$$
and exponentiating yields $n^2 \leq r$. We just proved via Euclidean geometry that multiplying two $n \times n$ matrices requires at least $n^2$ multiplications.

Of course, on a flat Euclidean triangle of side length $2$, the ratio of the perimeter ($6$) to the half-perimeter ($3$) is always locked at $6 / 3 = 2$, so a single flat triangle will never beat $\omega \ge 2$. To break past $2$ and reach $9/4$, we need to leave flat triangles behind and exploit the non-Euclidean $\mathrm{CAT}(0)$ geometry of the spectrum.

{{< details title="Where does 9/4 actually come from?" >}}
Consider instead a **tripod** $\mathcal{T}$: three unit segments $[0, 1]$ glued together at a single central hub $o$, with tips $x, y, z$. As a metric tree, $\mathcal{T}$ is $\mathrm{CAT}(0)$, and strictly non-Euclidean: the pairwise distances between the tips are still $d(x, y) = d(y, z) = d(z, x) = 2$, so the midpoint $o$ of $[x, y]$ lies at distance $1$ from $z$ (whereas in $\mathbb{R}^2$ it would have to lie at distance $\sqrt{3}$).

On the tips $\{x, y, z\}$ of this tripod, the left-hand side is:
$$p(\langle n, n, n \rangle_{\{x,y,z\}}) = (2 + 2 + 2)\log_2 n = 6\log_2 n.$$
If the three-way cost on the tips of the tripod drops from the flat value $3$ down to $c_{\{x,y,z\}} = 8/3$, then the exact same one-line monotonicity argument gives
$$6\log_2 n \leq \frac{8}{3}\log_2 r \quad \Longrightarrow \quad \log_2 r \ge \frac{6}{8/3}\log_2 n = \frac{9}{4}\log_2 n \quad \Longrightarrow \quad r \ge n^{9/4}.$$
Showing that this $8/3$ tripod threshold actually forces $\omega \ge 9/4$ is however harder than this, and I will not dive into that.
{{< /details >}}

Once you see that placing tensor legs in $\mathbb{R}^2$ turns algebraic rank computation into perimeters of convex hulls, it's already fairly clear that the framework is powerful. It is even wilder that it doesn't stop at complexity theory: in a second wave of preprints, OpenAI takes these exact same planar placed tensors, swaps the base field $\mathbb{F}$ for a number field $K$ with all its places $v$, and builds an *Arithmetic Tensor Geometry* aimed at things like the $abc$ conjecture, the Extended Riemann Hypothesis, and Schanuel's conjecture. But that's a story for a future post.

# Comments 
Sorry, I'm too lazy to load a proper comment system plugin: see the associated [github issue](https://github.com/Shika-B/Shika-B.github.io/issues/6).

[^1]: No additive inverse $-T$ for the direct sum $\oplus$.
