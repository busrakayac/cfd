Mesh.MshFileVersion = 2.2;
SetFactory("OpenCASCADE");
//channel_length = 0.0004;
//channel_height = 0.0004;
//cylinder_radius = 0.0001;
//elemsize = 2e-05;
//coarsening = 5.0;
// ======================================================
// 1. CROSS GEOMETRY
// ======================================================

L = channel_length;
W = channel_height;

// Outer boundary points
Point(1) = {-L, -W/2, 0, elemsize};
Point(2) = {-W/2, -W/2, 0, elemsize};
Point(3) = {-W/2, -L, 0, elemsize};
Point(4) = { W/2, -L, 0, elemsize};
Point(5) = { W/2, -W/2, 0, elemsize};
Point(6) = { L, -W/2, 0, elemsize};
Point(7) = { L, W/2, 0, elemsize};
Point(8) = { W/2, W/2, 0, elemsize};
Point(9) = { W/2, L, 0, elemsize};
Point(10) = {-W/2, L, 0, elemsize};
Point(11) = {-W/2, W/2, 0, elemsize};
Point(12) = {-L, W/2, 0, elemsize};
Point(13) = {0, 0.0001, 0, 1.0};
Point(14) = {0, -0.0001, 0, 1.0};

// Lines
Line(1) = {1,2};
Line(2) = {2,3};
Line(3) = {3,4};
Line(4) = {4,5};
Line(5) = {5,6};
Line(6) = {6,7};
Line(7) = {7,8};
Line(8) = {8,9};
Line(9) = {9,10};
Line(10) = {10,11};
Line(11) = {11,12};
Line(12) = {12,1};

Line Loop(100) = {1,2,3,4,5,6,7,8,9,10,11,12};
Plane Surface(200) = {100};

// ======================================================
// 2. CENTRAL SOLID DISK
// ======================================================
Disk(300) = {0.65,0.65,0,cylinder_radius};

// ======================================================
// 3. FLUID DOMAIN
// ======================================================
BooleanDifference(400) = { Surface{200}; Delete; }{ Surface{300}; };
A = newp; Point(A) = { 0, 0, 0 };
B = newp; Point(B) = { -cylinder_radius, 0, 0 };

_() = BooleanFragments{ Surface{300,400}; Point{A,B}; Delete; }{};

// ======================================================
// 4. BOUNDARY CLASSIFICATION
// ======================================================

bnd_fluid() = Abs(Boundary{ Surface{400}; });
bnd_solid() = Abs(Boundary{ Surface{300}; });

bnd_fluid -= bnd_solid();

inlet1() = {};
inlet2() = {};
outlet1() = {};
outlet2() = {};
wall() = {};

For i In {0:#bnd_fluid()-1}

pts[] = Boundary{ Curve{ bnd_fluid(i) }; };

xc = 0;
yc = 0;

For j In {0:#pts()-1}
coord[] = Point{ pts(j) };
xc += coord[0];
yc += coord[1];
EndFor

xc /= #pts();
yc /= #pts();

tol = 1e-12;

If (Abs(xc + L) < tol)
inlet1() += { bnd_fluid(i) };
ElseIf (Abs(xc - L) < tol)
inlet2() += { bnd_fluid(i) };
ElseIf (Abs(yc + L) < tol)
outlet1() += { bnd_fluid(i) };
ElseIf (Abs(yc - L) < tol)
outlet2() += { bnd_fluid(i) };
Else
wall() += { bnd_fluid(i) };
EndIf

EndFor

// ======================================================
// 5. PHYSICAL GROUPS
// ======================================================

Physical Surface("fluid") = {400};
Physical Surface("solid") = {300};

Physical Line("cylinder") = {bnd_solid()};
Physical Line("inlet1") = {inlet1()};
Physical Line("inlet2") = {inlet2()};
Physical Line("outlet1") = {outlet1()};
Physical Line("outlet2") = {outlet2()};
Physical Line("wall") = {wall()};
Physical Point("A") = {A};
Physical Point("B") = {B};


// ======================================================
// 6. MESH REFINEMENT: NO PARTICLE CASE
// ======================================================

Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeExtendFromBoundary = 0;

// Basic sizes
lc_center = elemsize;              // finest mesh: central junction
lc_corner = elemsize;              // finest mesh: re-entrant corners
lc_wall   = 1.5 * elemsize;        // moderately fine near walls
lc_far    = elemsize * coarsening; // coarser far from junction

// Do not allow the far-field mesh to become too coarse across the channel width.
// For a no-slip channel, W/10 is already quite coarse.
If (lc_far > W/10)
  lc_far = W/10;
EndIf

// ------------------------------------------------------
// Field 1: fine box around the central cross-junction
// ------------------------------------------------------
Field[1] = Box;
Field[1].VIn  = lc_center;
Field[1].VOut = lc_far;

Field[1].XMin = -0.75*W;
Field[1].XMax =  0.75*W;
Field[1].YMin = -0.75*W;
Field[1].YMax =  0.75*W;

Field[1].ZMin = -1e-6;
Field[1].ZMax =  1e-6;

// Smooth transition thickness
Field[1].Thickness = 0.75*W;


// ------------------------------------------------------
// Field 2-3: refinement near the four inner/re-entrant corners
// These are points 2, 5, 8, 11 in your geometry.
// ------------------------------------------------------
Field[2] = Distance;
Field[2].PointsList = {2, 5, 8, 11};

Field[3] = Threshold;
Field[3].InField = 2;
Field[3].DistMin = 0.0;
Field[3].DistMax = 0.30*W;
Field[3].SizeMin = lc_corner;
Field[3].SizeMax = lc_wall;


// ------------------------------------------------------
// Field 4-5: moderate refinement near all solid walls
// This helps resolve the no-slip velocity gradient.
// ------------------------------------------------------
Field[4] = Distance;
Field[4].CurvesList = {wall()};

Field[5] = Threshold;
Field[5].InField = 4;
Field[5].DistMin = 0.0;
Field[5].DistMax = 0.15*W;
Field[5].SizeMin = lc_wall;
Field[5].SizeMax = lc_far;


// ------------------------------------------------------
// Final background field: take the smallest requested size
// ------------------------------------------------------
Field[10] = Min;
Field[10].FieldsList = {1, 3, 5};

Background Field = 10;

