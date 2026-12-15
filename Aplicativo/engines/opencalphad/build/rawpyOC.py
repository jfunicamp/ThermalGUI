from __future__ import print_function, absolute_import, division
import _rawpyOC
import f90wrap.runtime
import logging
import numpy
import warnings
import weakref

class Rawopencalphad(f90wrap.runtime.FortranModule):
    """
    Module rawopencalphad
    Defined at pyOC.f90 lines 4-308
    """
    @f90wrap.runtime.register_class("rawpyOC.eq_wrapper")
    class eq_wrapper(f90wrap.runtime.FortranDerivedType):
        """
        Type(name=eq_wrapper)
        Defined at pyOC.f90 lines 43-44
        """
        def __init__(self, handle=None):
            """
            Automatically generated constructor for eq_wrapper
            
            self = Eq_Wrapper()
            Defined at pyOC.f90 lines 43-44
            
            Returns
            -------
            this : Eq_Wrapper
                Object to be constructed
            
            """
            f90wrap.runtime.FortranDerivedType.__init__(self)
            if isinstance(handle, numpy.ndarray) and handle.ndim == 1 and handle.dtype.num \
                == 5:
                self._handle = handle
                self._alloc = True
            else:
                result = _rawpyOC.f90wrap_rawopencalphad__eq_wrapper_initialise()
                self._handle = result[0] if isinstance(result, tuple) else result
                self._alloc = True
            self._setup_finalizer()
        
        def _setup_finalizer(self):
            """Set up weak reference destructor to prevent Fortran memory leaks."""
            if self._alloc:
                destructor = getattr(_rawpyOC, "f90wrap_rawopencalphad__eq_wrapper_finalise")
                self._finalizer = weakref.finalize(self, destructor, self._handle)
        
        _dt_array_initialisers = []
        
    
    @f90wrap.runtime.register_class("rawpyOC.comp_wrapper")
    class comp_wrapper(f90wrap.runtime.FortranDerivedType):
        """
        Type(name=comp_wrapper)
        Defined at pyOC.f90 lines 46-48
        """
        def __init__(self, handle=None):
            """
            Automatically generated constructor for comp_wrapper
            
            self = Comp_Wrapper()
            Defined at pyOC.f90 lines 46-48
            
            Returns
            -------
            this : Comp_Wrapper
                Object to be constructed
            
            """
            f90wrap.runtime.FortranDerivedType.__init__(self)
            if isinstance(handle, numpy.ndarray) and handle.ndim == 1 and handle.dtype.num \
                == 5:
                self._handle = handle
                self._alloc = True
            else:
                result = _rawpyOC.f90wrap_rawopencalphad__comp_wrapper_initialise()
                self._handle = result[0] if isinstance(result, tuple) else result
                self._alloc = True
            self._setup_finalizer()
        
        def _setup_finalizer(self):
            """Set up weak reference destructor to prevent Fortran memory leaks."""
            if self._alloc:
                destructor = getattr(_rawpyOC, "f90wrap_rawopencalphad__comp_wrapper_finalise")
                self._finalizer = weakref.finalize(self, destructor, self._handle)
        
        @property
        def n(self):
            """
            Element n ftype=integer  pytype=int32
            Defined at pyOC.f90 line 47
            """
            return _rawpyOC.f90wrap_comp_wrapper__get__n(self._handle)
        
        @n.setter
        def n(self, n):
            _rawpyOC.f90wrap_comp_wrapper__set__n(self._handle, n)
        
        @property
        def compnames(self):
            """
            Element compnames ftype=character(24) pytype=str array
            Defined at pyOC.f90 line 48
            """
            array_ndim, array_type, array_shape, array_handle = \
                _rawpyOC.f90wrap_comp_wrapper__array__compnames(self._handle)
            array_hash = hash((array_ndim, array_type, tuple(array_shape), array_handle))
            compnames = self._arrays.get(array_hash)
            if compnames is not None:
                # Validate cached array: check data pointer matches current handle (issue #222)
                # Arrays can be deallocated and reallocated at same address, invalidating cache
                if compnames.ctypes.data != array_handle:
                    compnames = None
            if compnames is None:
                try:
                    compnames = f90wrap.runtime.get_array(f90wrap.runtime.sizeof_fortran_t,
                                            self._handle,
                                            _rawpyOC.f90wrap_comp_wrapper__array__compnames)
                except TypeError:
                    compnames = f90wrap.runtime.direct_c_array(array_type, array_shape, \
                        array_handle)
                self._arrays[array_hash] = compnames
            return compnames
        
        @compnames.setter
        def compnames(self, compnames):
            self.compnames[...] = compnames
        
        def __str__(self):
            ret = ['<comp_wrapper>{\n']
            ret.append('    n : ')
            ret.append(repr(self.n))
            ret.append(',\n    compnames : ')
            ret.append(repr(self.compnames))
            ret.append('}')
            return ''.join(ret)
        
        _dt_array_initialisers = []
        
    
    @staticmethod
    def pygeterr(interface_call=False):
        """
        errorcode = pygeterr()
        Defined at pyOC.f90 lines 52-54
        
        Returns
        -------
        errorcode : int32
        """
        errorcode = _rawpyOC.f90wrap_rawopencalphad__pygeterr()
        return errorcode
    
    @staticmethod
    def pyseterr(errorcode, interface_call=False):
        """
        pyseterr(errorcode)
        Defined at pyOC.f90 lines 56-58
        
        Parameters
        ----------
        errorcode : int32
        """
        _rawpyOC.f90wrap_rawopencalphad__pyseterr(errorcode=errorcode)
    
    @staticmethod
    def pytqini(n, interface_call=False):
        """
        eq = pytqini(n)
        Defined at pyOC.f90 lines 60-64
        
        Parameters
        ----------
        n : int32
        
        Returns
        -------
        eq : Eq_Wrapper
        """
        eq = _rawpyOC.f90wrap_rawopencalphad__pytqini(n=n)
        eq = f90wrap.runtime.lookup_class("rawpyOC.eq_wrapper").from_handle(eq, \
            alloc=True)
        eq._setup_finalizer()
        return eq
    
    @staticmethod
    def pytqrfil(filename, eq, interface_call=False):
        """
        pytqrfil(filename, eq)
        Defined at pyOC.f90 lines 66-70
        
        Parameters
        ----------
        filename : str
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqrfil(filename=filename, eq=eq._handle)
    
    @staticmethod
    def pytqrpfil(filename, nsel, selel, eq, interface_call=False):
        """
        pytqrpfil(filename, nsel, selel, eq)
        Defined at pyOC.f90 lines 72-78
        
        Parameters
        ----------
        filename : str
        nsel : int32
        selel : str array
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqrpfil(filename=filename, nsel=nsel, \
            selel=selel, eq=eq._handle)
    
    @staticmethod
    def pytqgcom(self, interface_call=False):
        """
        comp = pytqgcom(self)
        Defined at pyOC.f90 lines 80-84
        
        Parameters
        ----------
        eq : Eq_Wrapper
        
        Returns
        -------
        comp : Comp_Wrapper
        """
        comp = _rawpyOC.f90wrap_rawopencalphad__pytqgcom(eq=self._handle)
        comp = f90wrap.runtime.lookup_class("rawpyOC.comp_wrapper").from_handle(comp, \
            alloc=True)
        comp._setup_finalizer()
        return comp
    
    @staticmethod
    def pytqgnp(eq, interface_call=False):
        """
        n = pytqgnp(eq)
        Defined at pyOC.f90 lines 86-90
        
        Parameters
        ----------
        eq : Eq_Wrapper
        
        Returns
        -------
        n : int32
        """
        n = _rawpyOC.f90wrap_rawopencalphad__pytqgnp(eq=eq._handle)
        return n
    
    @staticmethod
    def pytqgpn(phtupx, eq, interface_call=False):
        """
        phasename = pytqgpn(phtupx, eq)
        Defined at pyOC.f90 lines 92-97
        
        Parameters
        ----------
        phtupx : int32
        eq : Eq_Wrapper
        
        Returns
        -------
        phasename : str
        """
        phasename = _rawpyOC.f90wrap_rawopencalphad__pytqgpn(phtupx=phtupx, \
            eq=eq._handle)
        return phasename
    
    @staticmethod
    def pytqgpi(phasename, eq, interface_call=False):
        """
        phtupx = pytqgpi(phasename, eq)
        Defined at pyOC.f90 lines 99-104
        
        Parameters
        ----------
        phasename : str
        eq : Eq_Wrapper
        
        Returns
        -------
        phtupx : int32
        """
        phtupx = _rawpyOC.f90wrap_rawopencalphad__pytqgpi(phasename=phasename, \
            eq=eq._handle)
        return phtupx
    
    @staticmethod
    def pytqgpi2(phasename, eq, interface_call=False):
        """
        iph, ics = pytqgpi2(phasename, eq)
        Defined at pyOC.f90 lines 106-111
        
        Parameters
        ----------
        phasename : str
        eq : Eq_Wrapper
        
        Returns
        -------
        iph : int32
        ics : int32
        """
        iph, ics = _rawpyOC.f90wrap_rawopencalphad__pytqgpi2(phasename=phasename, \
            eq=eq._handle)
        return iph, ics
    
    @staticmethod
    def pytqgpcn2(n, c, interface_call=False):
        """
        csname = pytqgpcn2(n, c)
        Defined at pyOC.f90 lines 113-118
        
        Parameters
        ----------
        n : int32
        c : int32
        
        Returns
        -------
        csname : str
        """
        csname = _rawpyOC.f90wrap_rawopencalphad__pytqgpcn2(n=n, c=c)
        return csname
    
    @staticmethod
    def pytqgpcs(c, ielno, stoi, interface_call=False):
        """
        nspel, smass, qsp = pytqgpcs(c, ielno, stoi)
        Defined at pyOC.f90 lines 120-127
        
        Parameters
        ----------
        c : int32
        ielno : int array
        stoi : unknown array
        
        Returns
        -------
        nspel : int32
        smass : unknown
        qsp : unknown
        """
        nspel, smass, qsp = _rawpyOC.f90wrap_rawopencalphad__pytqgpcs(c=c, ielno=ielno, \
            stoi=stoi)
        return nspel, smass, qsp
    
    @staticmethod
    def pytqphsts(phtupx, newstat, val, eq, interface_call=False):
        """
        pytqphsts(phtupx, newstat, val, eq)
        Defined at pyOC.f90 lines 129-133
        
        Parameters
        ----------
        phtupx : int32
        newstat : int32
        val : unknown
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqphsts(phtupx=phtupx, newstat=newstat, \
            val=val, eq=eq._handle)
    
    @staticmethod
    def pytqphsts2(phnames, newstat, val, eq, interface_call=False):
        """
        pytqphsts2(phnames, newstat, val, eq)
        Defined at pyOC.f90 lines 135-140
        
        Parameters
        ----------
        phnames : str
        newstat : int32
        val : unknown
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqphsts2(phnames=phnames, newstat=newstat, \
            val=val, eq=eq._handle)
    
    @staticmethod
    def pytqsetc(stavar, nn1, nn2, value, eq, interface_call=False):
        """
        cnum = pytqsetc(stavar, nn1, nn2, value, eq)
        Defined at pyOC.f90 lines 142-150
        
        Parameters
        ----------
        stavar : str
        nn1 : int32
        nn2 : int32
        value : unknown
        eq : Eq_Wrapper
        
        Returns
        -------
        cnum : int32
        """
        cnum = _rawpyOC.f90wrap_rawopencalphad__pytqsetc(stavar=stavar, nn1=nn1, \
            nn2=nn2, value=value, eq=eq._handle)
        return cnum
    
    @staticmethod
    def pytqtgsw(i, interface_call=False):
        """
        pytqtgsw(i)
        Defined at pyOC.f90 lines 152-155
        
        Parameters
        ----------
        i : int32
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqtgsw(i=i)
    
    @staticmethod
    def pytqce(target, nn1, nn2, value, eq, interface_call=False):
        """
        pytqce(target, nn1, nn2, value, eq)
        Defined at pyOC.f90 lines 157-163
        
        Parameters
        ----------
        target : str
        nn1 : int32
        nn2 : int32
        value : unknown
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqce(target=target, nn1=nn1, nn2=nn2, \
            value=value, eq=eq._handle)
    
    @staticmethod
    def pytqgetv(stavar, nn1, nn2, nn3in, values, eq, interface_call=False):
        """
        nn3out = pytqgetv(stavar, nn1, nn2, nn3in, values, eq)
        Defined at pyOC.f90 lines 165-173
        
        Parameters
        ----------
        stavar : str
        nn1 : int32
        nn2 : int32
        nn3in : int32
        values : unknown array
        eq : Eq_Wrapper
        
        Returns
        -------
        nn3out : int32
        """
        nn3out = _rawpyOC.f90wrap_rawopencalphad__pytqgetv(stavar=stavar, nn1=nn1, \
            nn2=nn2, nn3in=nn3in, values=values, eq=eq._handle)
        return nn3out
    
    @staticmethod
    def pytqgphc1(iph, cinsub, spix, yfrac, sites, extra, eq, interface_call=False):
        """
        nsub = pytqgphc1(iph, cinsub, spix, yfrac, sites, extra, eq)
        Defined at pyOC.f90 lines 175-182
        
        Parameters
        ----------
        iph : int32
        cinsub : int array
        spix : int array
        yfrac : unknown array
        sites : unknown array
        extra : unknown array
        eq : Eq_Wrapper
        
        Returns
        -------
        nsub : int32
        """
        nsub = _rawpyOC.f90wrap_rawopencalphad__pytqgphc1(iph=iph, cinsub=cinsub, \
            spix=spix, yfrac=yfrac, sites=sites, extra=extra, eq=eq._handle)
        return nsub
    
    @staticmethod
    def pytqsphc1(nn1, yfra, extra, eq, interface_call=False):
        """
        pytqsphc1(nn1, yfra, extra, eq)
        Defined at pyOC.f90 lines 184-189
        
        Parameters
        ----------
        nn1 : int32
        yfra : unknown array
        extra : unknown array
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqsphc1(nn1=nn1, yfra=yfra, extra=extra, \
            eq=eq._handle)
    
    @staticmethod
    def pytqcph1(nn1, nn2, nn3, gtp, dgdy, d2gdydt, d2gdydp, d2gdy2, eq, \
        interface_call=False):
        """
        pytqcph1(nn1, nn2, nn3, gtp, dgdy, d2gdydt, d2gdydp, d2gdy2, eq)
        Defined at pyOC.f90 lines 191-196
        
        Parameters
        ----------
        nn1 : int32
        nn2 : int32
        nn3 : int32
        gtp : unknown array
        dgdy : unknown array
        d2gdydt : unknown array
        d2gdydp : unknown array
        d2gdy2 : unknown array
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqcph1(nn1=nn1, nn2=nn2, nn3=nn3, gtp=gtp, \
            dgdy=dgdy, d2gdydt=d2gdydt, d2gdydp=d2gdydp, d2gdy2=d2gdy2, eq=eq._handle)
    
    @staticmethod
    def pytqcph2(nn1, nn2, nn3, nn4, eq, interface_call=False):
        """
        pytqcph2(nn1, nn2, nn3, nn4, eq)
        Defined at pyOC.f90 lines 198-202
        
        Parameters
        ----------
        nn1 : int32
        nn2 : int32
        nn3 : int32
        nn4 : int32
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqcph2(nn1=nn1, nn2=nn2, nn3=nn3, nn4=nn4, \
            eq=eq._handle)
    
    @staticmethod
    def pytqcph3(nn1, nn2, g, eq, interface_call=False):
        """
        pytqcph3(nn1, nn2, g, eq)
        Defined at pyOC.f90 lines 204-209
        
        Parameters
        ----------
        nn1 : int32
        nn2 : int32
        g : unknown array
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqcph3(nn1=nn1, nn2=nn2, g=g, eq=eq._handle)
    
    @staticmethod
    def pytqdceq(name, interface_call=False):
        """
        pytqdceq(name)
        Defined at pyOC.f90 lines 211-214
        
        Parameters
        ----------
        name : str
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqdceq(name=name)
    
    @staticmethod
    def pytqcceq(name, eq, interface_call=False):
        """
        nn1, neweq = pytqcceq(name, eq)
        Defined at pyOC.f90 lines 216-222
        
        Parameters
        ----------
        name : str
        eq : Eq_Wrapper
        
        Returns
        -------
        nn1 : int32
        neweq : Eq_Wrapper
        """
        nn1, neweq = _rawpyOC.f90wrap_rawopencalphad__pytqcceq(name=name, eq=eq._handle)
        neweq = f90wrap.runtime.lookup_class("rawpyOC.eq_wrapper").from_handle(neweq, \
            alloc=True)
        neweq._setup_finalizer()
        return nn1, neweq
    
    @staticmethod
    def pytqselceq(name, interface_call=False):
        """
        eq = pytqselceq(name)
        Defined at pyOC.f90 lines 224-228
        
        Parameters
        ----------
        name : str
        
        Returns
        -------
        eq : Eq_Wrapper
        """
        eq = _rawpyOC.f90wrap_rawopencalphad__pytqselceq(name=name)
        eq = f90wrap.runtime.lookup_class("rawpyOC.eq_wrapper").from_handle(eq, \
            alloc=True)
        eq._setup_finalizer()
        return eq
    
    @staticmethod
    def pytqcref(ciel, phase, tpref, eq, interface_call=False):
        """
        pytqcref(ciel, phase, tpref, eq)
        Defined at pyOC.f90 lines 230-236
        
        Parameters
        ----------
        ciel : int32
        phase : str
        tpref : unknown array
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqcref(ciel=ciel, phase=phase, tpref=tpref, \
            eq=eq._handle)
    
    @staticmethod
    def pytqlr(lut, eq, interface_call=False):
        """
        pytqlr(lut, eq)
        Defined at pyOC.f90 lines 238-242
        
        Parameters
        ----------
        lut : int32
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqlr(lut=lut, eq=eq._handle)
    
    @staticmethod
    def pytqlc(lut, eq, interface_call=False):
        """
        pytqlc(lut, eq)
        Defined at pyOC.f90 lines 244-248
        
        Parameters
        ----------
        lut : int32
        eq : Eq_Wrapper
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqlc(lut=lut, eq=eq._handle)
    
    @staticmethod
    def pytqquiet(yes, interface_call=False):
        """
        pytqquiet(yes)
        Defined at pyOC.f90 lines 250-253
        
        Parameters
        ----------
        yes : bool
        """
        _rawpyOC.f90wrap_rawopencalphad__pytqquiet(yes=yes)
    
    @staticmethod
    def pygetsv(statevar, eq, interface_call=False):
        """
        value = pygetsv(statevar, eq)
        Defined at pyOC.f90 lines 257-266
        
        Parameters
        ----------
        statevar : str
        eq : Eq_Wrapper
        
        Returns
        -------
        value : unknown
        """
        value = _rawpyOC.f90wrap_rawopencalphad__pygetsv(statevar=statevar, \
            eq=eq._handle)
        return value
    
    @staticmethod
    def pysetgsbit(bit, on, interface_call=False):
        """
        old = pysetgsbit(bit, on)
        Defined at pyOC.f90 lines 271-281
        
        Parameters
        ----------
        bit : int32
        on : int32
        
        Returns
        -------
        old : int32
        """
        old = _rawpyOC.f90wrap_rawopencalphad__pysetgsbit(bit=bit, on=on)
        return old
    
    @staticmethod
    def pygridcand(phtupx, nbest, mxy, ycand, dgcand, eq, interface_call=False):
        """
        ny, ncand = pygridcand(phtupx, nbest, mxy, ycand, dgcand, eq)
        Defined at pyOC.f90 lines 287-298
        
        Parameters
        ----------
        phtupx : int32
        nbest : int32
        mxy : int32
        ycand : unknown array
        dgcand : unknown array
        eq : Eq_Wrapper
        
        Returns
        -------
        ny : int32
        ncand : int32
        """
        ny, ncand = _rawpyOC.f90wrap_rawopencalphad__pygridcand(phtupx=phtupx, \
            nbest=nbest, mxy=mxy, ycand=ycand, dgcand=dgcand, eq=eq._handle)
        return ny, ncand
    
    @staticmethod
    def pyphasebit(phtupx, ibit, interface_call=False):
        """
        res = pyphasebit(phtupx, ibit)
        Defined at pyOC.f90 lines 302-308
        
        Parameters
        ----------
        phtupx : int32
        ibit : int32
        
        Returns
        -------
        res : int32
        """
        res = _rawpyOC.f90wrap_rawopencalphad__pyphasebit(phtupx=phtupx, ibit=ibit)
        return res
    
    _dt_array_initialisers = []
    
    

rawopencalphad = Rawopencalphad()

