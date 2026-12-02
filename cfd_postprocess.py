from matplotlib import bezier
from nutils import cli, export, function, testing
from nutils.mesh import gmsh
from nutils.numeric import inv
from nutils.solver import System
from nutils.SI import Length, Density, Viscosity, Velocity, Time, Pressure, Acceleration
from nutils.expression_v2 import Namespace
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import treelog as log
import numpy
import matplotlib.pyplot as plt
import os


@dataclass
class Domain:
    '''Parameters for the domain geometry.

    The default values match Table 1 of Turek and Hron [1].'''

    channel_length: Length = Length('0.0008m')
    channel_height: Length = Length('0.0004m')
    cylinder_radius: Length = Length('0.00003m')
    
    elemsize: Length = Length('0.00002m')
    coarsening: float = 5.

    def generate_mesh(self):
        'Call gmsh to generate mesh and return topo, geom tuple.'

        u = Length('m') # reference length for mesh generation

        topo, geom = gmsh(
            Path(__file__).parent/'crosschannel_cfd.geo',
            dimension=2,
            order=2,
            numbers={
                 'channel_length': self.channel_length/u,
                 'channel_height': self.channel_height/u,
                 'cylinder_radius': self.cylinder_radius/u,
                 'elemsize': self.elemsize/u,
                 'coarsening': self.coarsening})

        bezier = topo.sample('bezier', 2)
        #bezier_cylinder = topo['fluid'].boundary['cylinder'].sample('bezier', 3)
        #A = topo.points['A'].sample('gauss', 1).eval(geom)

        with export.mplfigure('mesh.jpg', dpi=150) as fig:
            ax = fig.add_subplot(111)
            export.triplot(ax, bezier.eval(geom), hull=bezier.hull)
            #export.triplot(ax, bezier_cylinder.eval(geom), hull=bezier_cylinder.tri, linewidth=1, linecolor='b')

            L = self.channel_length/u
            W = self.channel_height/u
            ax.set_xlim(-L, L)
            ax.set_ylim(-L, L)
            
 
        return topo, geom * u


@dataclass
class Solid:
    '''Parameters for the solid problem.'''

    density: Density = Density('1kg/L')
    poisson_ratio: float = .4
    shear_modulus: Pressure = Pressure('.5MPa')
    gravity: Acceleration = Acceleration('0m/s2')

    def lame_parameters(self):
        'Return tuple of first and second lame parameter.'

        return 2 * self.shear_modulus * self.poisson_ratio / (1 - 2 * self.poisson_ratio), self.shear_modulus

    def young(self):
        "Return Young's elasticity modulus."

        return 2 * self.shear_modulus * (1 + self.poisson_ratio)


@dataclass
class Fluid:
    '''Parameters for the fluid problem.'''

    density: Density = Density('10kg/L')
    viscosity: Viscosity = Viscosity('0.05Pa*s')
    velocity: Velocity = Velocity('0.0833m/s')

    def reynolds(self, reference_length):
        'Return Reynolds number for given reference length'

        return self.density * self.velocity * reference_length / self.viscosity


@dataclass
class Dynamic:
    '''Parameters relating to time dependence.'''

    timestep: Time = Time('1ms') # simulation time step size
    endtime: Time = Time('2s') # total duration of the simulation
    init: Time = Time('2s') # duration of the ramp-up phase
    window: Time = Time('1s') # sliding window length for time series plots
    gamma: float = .5
    beta: float = .25

    def __post_init__(self):
        self.timeseries = defaultdict(deque(maxlen=round(self.window / self.timestep)).copy)

    def ramp_up(self, t):
        'Return inflow ramp-up scale factor at given time.'

        return .5 - .5 * numpy.cos(numpy.pi * min(t / self.init, 1))

    @property
    def times(self):
        'Return all configured time steps for the simulation.'

        return numpy.arange(1, self.endtime / self.timestep + .5) * self.timestep

    def add_and_plot(self, name, t, v, ax):
        'Add data point and plot time series for past window.'

        d = self.timeseries[name]
        d.append((t, v))
        times, values = numpy.stack(d, axis=1)
        ax.plot(times, values)
        ax.set_ylabel(name)
        ax.grid()
        ax.autoscale(enable=True, axis='x', tight=True)
        vmin, vmax = numpy.quantile(values, [0,1])
        vmean = (vmax + vmin) / 2
        values -= vmean
        icross, = numpy.nonzero(values[1:] * values[:-1] < 0)
        if len(icross) >= 4: # minimum of two up, two down
            tcross = (times[icross] * values[icross+1] - times[icross+1] * values[icross]) / (values[icross+1] - values[icross])
            ax.plot(tcross, [vmean] * len(icross), '+')
            ax.text(tcross[numpy.diff(tcross).argmax():][:2].mean(), vmean,
                s=f'{vmean:+.4f}\n±{(vmax-vmin)/2:.4f}\n↻{(tcross[2:]-tcross[:-2]).mean():.4f}',
                va='center', ha='center', multialignment='right')

    # The Newmark-beta scheme is used for time integration. For our formulation
    # to support both stationary and dynamic simulations, we take displacement
    # (solid) and velocity (fluid) as primary variables, with time derivatives
    # introduced via helper arguments that are updated after every solve.
    #
    # d = d0 + δt u0 + .5 δt^2 aβ, where aβ = (1-2β) a0 + 2β a
    # => δd = δt u0 + δt^2 [ .5 a0 + β δa ]
    # => δa = [ δd / δt^2 - u0 / δt - .5 a0 ] / β
    #
    # u = u0 + δt aγ, where aγ = (1-γ) a0 + γ a
    # => δu = δt [ a0 + γ δa ]
    # => δa = [ δu / δt - a0 ] / γ

    def newmark_defo_args(self, d, d0=0., u0δt=0., a0δt2=0., **args):
        δaδt2 = (d - d0 - u0δt - .5 * a0δt2) / self.beta
        uδt = u0δt + a0δt2 + self.gamma * δaδt2
        aδt2 = a0δt2 + δaδt2
        return dict(args, d=d+uδt+.5*aδt2, d0=d, u0δt=uδt, a0δt2=aδt2)

    def newmark_defo(self, d):
        D = self.newmark_defo_args(d, *[function.replace_arguments(d, [('d', t)]) for t in ('d0', 'u0δt', 'a0δt2')])
        return D['u0δt'] / self.timestep, D['a0δt2'] / self.timestep**2

    def newmark_velo_args(self, u, u0=0., a0δt=0., **args):
        aδt = a0δt + (u - u0 - a0δt) / self.gamma
        return dict(args, u=u+aδt, u0=u, a0δt=aδt)

    def newmark_velo(self, u):
        D = self.newmark_velo_args(u, *[function.replace_arguments(u, [('u', t)]) for t in ('u0', 'a0δt')])
        return D['a0δt'] / self.timestep


def main(domain: Domain = Domain(), solid: Optional[Solid] = None, fluid: Optional[Fluid] = Fluid(), dynamic: Optional[Dynamic] = None):
    '''Turek Hron benchmark problem

    This is a monolythic ALE (Arbitrary Lagrangian Eulerian) implementation of
    the fluid-structure interaction benchmark defined in 2006 by [Turek and
    Hron](https://doi.org/10.1007/3-540-34596-5_15). The implementation covers
    all fluid dynamics tests CFD1, CFD2 and CFD3, all structural tests CSM1,
    CSM2 and CSM3, and all interaction tests FSI1, FSI2 and FSI3, as well as
    freely defined variants thereof.'''

    assert solid or fluid, 'nothing to compute'
    Re_target = float(os.environ.get('RE_TARGET', '10'))
    Umean = 2 * fluid.velocity / 3
    W = domain.channel_height
    fluid.viscosity = fluid.density * Umean * W / Re_target

    if fluid:
        log.info('Re:', fluid.density * Umean * W / fluid.viscosity)
        if solid:
            log.info('Ae:', solid.young() / fluid.density / fluid.velocity**2)
            log.info('β:',  solid.density / fluid.density)

    topo, geom = domain.generate_mesh()

    bezier = topo['fluid'].sample('bezier', 3)
    #bezier = bezier.subset(bezier.eval(geom[0]) < 2.2*domain.channel_height)
    #bbezier = topo['fluid'].boundary['cylinder'].sample('bezier', 3)

    res = 0.
    cons = {}
    args = {}

    ns = Namespace()
    ns.δ = function.eye(2)
    ns.xref = geom
    ns.define_for('xref', gradient='∇ref', jacobians=('dVref', 'dSref'))

    if solid:

        ns.ρs = solid.density
        ns.λs, ns.μs = solid.lame_parameters()
        ns.g = -solid.gravity * ns.δ[1]

        # Deformation, velocity and acceleration are defined on the entire
        # domain, solving for conservation of momentum on the solid domain and
        # a mesh continuation problem on the fluid domain. While the latter is
        # used only when fluid is enabled, we include it regardless both for
        # simplicity and for testing purposes.
        ns.d = topo.field('d', btype='std', degree=2, shape=(2,)) * domain.cylinder_radius # deformation at the end of the timestep
        if dynamic:
            ns.v, ns.a = dynamic.newmark_defo(ns.d)
        else:
            ns.a = Acceleration.wrap(function.zeros((2,)))

        # Deformed geometry
        ns.δ_ij = 'δ_ij'

        ns.x_i = 'xref_i + d_i'
        ns.F_ij = '∇ref_j(x_i)' # deformation gradient tensor
        ns.C_ij = 'F_ki F_kj' # right Cauchy-Green deformation tensor
        ns.E_ij = '.5 (C_ij - δ_ij)' # Green-Lagrangian strain tensor
        ns.S_ij = 'λs E_kk δ_ij + 2 μs E_ij' # 2nd Piola–Kirchhoff stress
        #ns.Cinv = inv(ns.C)
        ns.J = numpy.linalg.det(ns.F)
        #ns.S_ij     = 'μs (δ_ij - Cinv_ij) + λs ln(J) Cinv_ij'
        ns.P_ij     = 'F_ik S_kj'
        
        # Momentum balance: ρs (a - g) = div P
        ns.dtest = function.replace_arguments(ns.d, 'd:dtest') / (solid.shear_modulus * domain.cylinder_radius**2)
        res += topo['solid'].integral('(∇ref_j(dtest_i) P_ij + dtest_i ρs (a_i - g_i)) dVref' @ ns, degree=4)

        # In the momentum balance above, the only test and trial dofs involved
        # are those that have support on the solid domain. The remaining trial
        # dofs will follow from minimizing a mesh energy functional, using the
        # solid deformation as a boundary constraint so that the continuation
        # problem does not feed back into the physics. To achieve this within a
        # monolythic setting, we establish a boolean array 'dfluid' to select
        # all dofs that are exclusively supported by the fluid domain, and use
        # it to restrict the minimization problem to the remaining dofs via the
        # linearize operation.
        mesh_energy = topo['fluid'].integral('C_kk - 2 log(J)' @ ns, degree=4) # Neo-Hookean with jacobian based stiffness
        #mesh_energy = topo['fluid'].integral('∇ref_k(d_i) ∇ref_k(d_i) dVref' @ ns,degree=4)/ (domain.cylinder_radius**2)
        sqr = topo['solid'].integral('d_k d_k dVref' @ ns, degree=4) / domain.cylinder_radius**4
        dfluid = numpy.isnan(System(sqr, trial='d').solve_constraints(droptol=1e-9)['d']) # true if dof is not supported by solid domain
        res += function.linearize(mesh_energy, {'d': function.arguments_for(res)['dtest'] * dfluid})

        # Deformation constraints: fixed at exterior boundary and cylinder
        sqr = topo.boundary.integral('d_k d_k dSref' @ ns, degree=4) / domain.cylinder_radius**3
        cons = System(sqr, trial='d').solve_constraints(droptol=1e-9, constrain=cons)

        # Zero initial deformation
        args['d'] = numpy.zeros(function.arguments_for(res)['d'].shape)

    else: # fully rigid solid

        ns.x = ns.xref
        ns.v = Velocity.wrap(function.zeros((2,)))
        ns.a = Acceleration.wrap(function.zeros((2,)))

    if fluid:

        ns.ρf = fluid.density
        ns.μf = fluid.viscosity

        ns.define_for('x', gradient='∇', normal='n', jacobians=('dV', 'dS'))

        # The fluid velocity is defined relative to the mesh velocity, which
        # helps to impose the no slip condition on the elastic structure.
        # Furthermore, in ALE the material derivative convects only with this
        # relative component.
        ns.urel = topo['fluid'].field('u', btype='std', degree=2, shape=(2,)) * fluid.velocity
        if dynamic:
            ns.arel = dynamic.newmark_velo(ns.urel)
            ns.u_i = 'v_i + urel_i'
            ns.DuDt_i = 'a_i + arel_i + ∇_j(u_i) urel_j' # material derivative
        else:
            ns.u = ns.urel
            ns.DuDt_i = '∇_j(u_i) u_j'

        ns.p = topo['fluid'].field('p', btype='std', degree=1) * fluid.viscosity * fluid.velocity / domain.cylinder_radius
        ns.σ_ij = 'μf (∇_j(u_i) + ∇_i(u_j)) - p δ_ij' # fluid stress tensor

        # ------------------------------------------------------------
        # Dimensionless strain rate along centreline
        # epsdot = ∂u_y / ∂y
        # epsdot_nd = epsdot / (Umean / w)
        # ------------------------------------------------------------
        ns.channelwidth = domain.channel_height

        # With the current inlet profile:
        # uin = fluid.velocity * (1 - (2y/H)^2)
        # fluid.velocity is the maximum velocity, so Umean = 2/3 Umax.
        ns.Umean = 2 * fluid.velocity / 3

        ns.epsdot = '∇_1(u_1)'
        ns.epsdotnd = 'epsdot channelwidth / Umean'

        ns.uxx = '∇_0(u_0)'
        ns.uxy = '∇_1(u_0)'
        ns.uyx = '∇_0(u_1)'
        ns.uyy = '∇_1(u_1)'
        
        ns.Dxx = 'uxx'
        ns.Dyy = 'uyy'
        ns.Dxy = '.5 (uxy + uyx)'

        ns.Wxy = '.5 (uxy - uyx)'

        ns.Dmag = 'sqrt(2 (Dxx^2 + Dyy^2 + 2 Dxy^2))'
        ns.Wmag = 'sqrt(4 Wxy^2)'
        
        # Dimensionless strain-rate magnitude:
        # ||D||* = (w/Umean) sqrt(2 D:D)
        # ns.Dmagnd = 'Dmag channelwidth / Umean'

        ns.epsflow = 1e-30 * fluid.velocity / domain.cylinder_radius

        ns.Delta = '(Dmag - Wmag) / (Dmag + Wmag + epsflow)'


        # Project Poiseuille inflow at inlet (exact because of quadratic
        # velocity basis), parallel outflow at outlet, and no-slip conditions
        # for the relative velocity at the remaining boundaries.
        y = ns.xref[1] / domain.channel_height
        H = domain.channel_height/ domain.channel_height

        #ns.uin = 6 * fluid.velocity * y * (1 - y) # Posseuille profile
        

        ns.uin = fluid.velocity * (1 - (2*y/H)**2)
        sqr = topo['fluid'].boundary['wall,cylinder'].integral('urel_k urel_k dSref' @ ns, degree=4) / (domain.cylinder_radius * fluid.velocity**2)
        sqr += (topo['fluid'].boundary['inlet1'].integral('(urel_0 - uin)^2 dSref' @ ns, degree=4)/ (domain.cylinder_radius * fluid.velocity**2))
        sqr += (topo['fluid'].boundary['inlet2'].integral('(urel_0 + uin)^2 dSref' @ ns, degree=4)/ (domain.cylinder_radius * fluid.velocity**2))
        sqr += (topo['fluid'].boundary['inlet1,inlet2'].integral('urel_1^2 dSref' @ ns, degree=4)/ (domain.cylinder_radius * fluid.velocity**2))
        sqr += (topo['fluid'].boundary['outlet1,outlet2'].integral('urel_0^2 dSref' @ ns, degree=4)/ (domain.cylinder_radius * fluid.velocity**2))
        cons = System(sqr, trial='u').solve_constraints(droptol=1e-9, constrain=cons) # exact projection
        ucons = cons['u'] # save for ramp-up phase

        # Momentum balance: ρf Du/Dt = ∇σ => ∀v ∫ (v ρf Du/Dt + ∇v:σ) = ∮ v·σ·n = 0
        ns.utest = function.replace_arguments(ns.urel, 'u:utest') / fluid.viscosity / fluid.velocity**2
        res += topo['fluid'].integral('(utest_i ρf DuDt_i + ∇_j(utest_i) σ_ij) dV' @ ns, degree=4)

        # Incompressibility: div u = 0
        ns.ptest = function.replace_arguments(ns.p, 'p:ptest') / fluid.viscosity / fluid.velocity**2
        res += topo['fluid'].integral('ptest ∇_k(u_k) dV' @ ns, degree=4)

        if solid:
            # The action of fluid stress on the solid is imposed weakly by
            # lifting the test functions into the fluid domain, using the
            # identity ∮ d·σ·n = ∫ ∇(d·σ) = ∫ (∇d:σ + d·∇σ) = ∫ (∇d:σ + ρf
            # d·Du/Dt). We need the inverse of the dfluid mask to exclude dofs
            # without support on the boundary.
            dsolid = ~dfluid # true if dof is (partially) supported by solid domain
            res += function.replace_arguments(
                topo['fluid'].integral('(dtest_i ρf DuDt_i + ∇_j(dtest_i) σ_ij) dV' @ ns, degree=4),
                {'dtest': function.arguments_for(res)['dtest'] * dsolid})

        # The net force will likewise be evaluated weakly, via the identity F =
        # ∮ σ·n = ∮ λ σ·n = ∫ ∇(λ σ) = ∫ (∇λ·σ + λ ∇σ) = ∫ (∇λ·σ + λ ρf Du/Dt),
        # with λ = 1 on the boundary and lifted into the fluid domain.
        lift = topo['fluid'].field('lift', btype='std', degree=2) # same basis as urel, but scalar
        #sqr = topo['fluid'].boundary['cylinder'].integral((lift - 1)**2, degree=4)
        #lcons = System(sqr, trial='lift').solve_constraints(droptol=1e-9)
        #ns.λ = function.replace_arguments(lift, {'lift': numpy.nan_to_num(lcons['lift'])})
        #F = topo['fluid'].integral('-(∇_j(λ) σ_ij + λ ρf DuDt_i) dV' @ ns, degree=4)

        # Zero initial velocity
    args['u'] = numpy.zeros(function.arguments_for(res)['u'].shape)

    L_m = float(domain.channel_length / Length('1m'))
    xline_m = numpy.linspace(-0.999 * L_m, 0.999 * L_m, 601)
    xline_m[300] = 0.0

    centerline_points = numpy.column_stack([xline_m, numpy.zeros_like(xline_m)]) * Length('1m')
    centerline_sample = topo['fluid'].locate(ns.x, centerline_points, tol=1e-6 * domain.elemsize)

    diag_dir = Path('postprocessing')
    diag_dir.mkdir(parents=True, exist_ok=True)

    trial = 'upd'[0 if fluid else 2:2 if not solid else 3]
    system = System(res, trial=list(trial), test=[t+'test' for t in trial])


    #for t in log.iter.fraction('timestep', dynamic.times) if dynamic else [Time.wrap(float('inf'))]:
    time_iterator  = log.iter.fraction('timestep', dynamic.times) if dynamic else [Time.wrap(float('inf'))]
    for istep, t in enumerate(time_iterator, start=1):

        if dynamic:
            if solid:
                args = dynamic.newmark_defo_args(**args)
            if fluid:
                args = dynamic.newmark_velo_args(**args)
                cons['u'] = ucons * dynamic.ramp_up(t) # constrain inflow at end of time step

        args = system.solve(constrain=cons, arguments=args, tol=1e-9)
    W_m = float(W / Length('1m'))
    U_mps = float(Umean / Velocity('1m/s'))

    fields = [ns.x, ns.u, ns.uxx * W/Umean, ns.uxy * W/Umean, ns.uyx * W/Umean, ns.uyy * W/Umean]

    for name, sample in [('flowfield', bezier), ('centerline', centerline_sample)]:
        x, u, gxx, gxy, gyx, gyy = sample.eval(fields, arguments=args)
        gradients = numpy.column_stack([gxx, gxy, gyx, gyy]) * U_mps/W_m
        data = numpy.column_stack([x/Length('1m'), u/Velocity('1m/s'), gradients])

        if name == 'centerline':
            data = data[numpy.argsort(data[:, 0])]

        numpy.savetxt(diag_dir / f'{name}.csv', data, delimiter=',', header='x,y,ux,uy,duxdx,duxdy,duydx,duydy', comments='')

    numpy.savetxt(diag_dir / 'triangles.csv', bezier.tri, fmt='%d', delimiter=',', header='i,j,k', comments='')

    rho = float(fluid.density / Density('1kg/L')) * 1000
    mu = float(fluid.viscosity / Viscosity('1Pa*s'))
    t_s = float(t / Time('1s')) if dynamic else numpy.nan

    numpy.savetxt(diag_dir / 'parameters.csv', [[Re_target, U_mps, W_m, rho, mu, t_s]], delimiter=',', header='Re,Umean,W,rho,mu,time', comments='')

       

if __name__ == '__main__':
          cli.choose(main)


