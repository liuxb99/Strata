// Bounded independent GGUF parser and Q8_0 decoder. No Strata quantizer linkage.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

var le = binary.LittleEndian

func ck(b bool, m string) {
	if !b {
		panic(m)
	}
}
func err(e error) {
	if e != nil {
		panic(e)
	}
}

type cursor struct {
	b []byte
	p int
}

func (c *cursor) take(n uint64) []byte {
	ck(n <= uint64(len(c.b)-c.p), "header overrun")
	v := c.b[c.p : c.p+int(n)]
	c.p += int(n)
	return v
}
func (c *cursor) u32() uint32 { return le.Uint32(c.take(4)) }
func (c *cursor) u64() uint64 { return le.Uint64(c.take(8)) }
func (c *cursor) s() string   { return string(c.take(c.u64())) }
func (c *cursor) value(t uint32, depth int) {
	ck(depth < 3, "metadata nesting")
	switch t {
	case 0, 1, 7:
		c.take(1)
	case 2, 3:
		c.take(2)
	case 4, 5, 6:
		c.take(4)
	case 8:
		c.s()
	case 9:
		et, n := c.u32(), c.u64()
		ck(n <= 1<<24, "array count")
		for i := uint64(0); i < n; i++ {
			c.value(et, depth+1)
		}
	case 10, 11, 12:
		c.take(8)
	default:
		panic("unsupported metadata type")
	}
}

type tensor struct {
	name   string
	shape  []uint64
	typ    uint32
	off, n uint64
}
type header struct {
	keys               []string
	meta               map[string][]byte
	t                  []tensor
	align, start, size uint64
}

func mult(a, b uint64) uint64 { ck(a == 0 || b <= math.MaxUint64/a, "overflow"); return a * b }
func add(a, b uint64) uint64  { ck(a <= math.MaxUint64-b, "overflow"); return a + b }
func readH(f *os.File) header {
	st, e := f.Stat()
	err(e)
	ck(st.Size() > 0, "empty")
	sz := st.Size()
	cap := sz
	if cap > 4<<20 {
		cap = 4 << 20
	}
	b := make([]byte, cap)
	_, e = io.ReadFull(f, b)
	err(e)
	c := cursor{b: b}
	ck(string(c.take(4)) == "GGUF" && c.u32() == 3, "bad magic/version")
	nt, nk := c.u64(), c.u64()
	ck(nt <= 4096 && nk <= 4096, "header count")
	h := header{meta: map[string][]byte{}, align: 32, size: uint64(sz)}
	for i := uint64(0); i < nk; i++ {
		k := c.s()
		p := c.p
		ty := c.u32()
		c.value(ty, 0)
		_, ok := h.meta[k]
		ck(!ok, "duplicate metadata")
		h.meta[k] = append([]byte(nil), b[p:c.p]...)
		h.keys = append(h.keys, k)
		if k == "general.alignment" {
			ck(ty == 4, "alignment type")
			h.align = uint64(le.Uint32(b[p+4 : c.p]))
		}
	}
	seen := map[string]bool{}
	for i := uint64(0); i < nt; i++ {
		t := tensor{name: c.s(), n: 1}
		ck(!seen[t.name], "duplicate tensor")
		seen[t.name] = true
		nd := c.u32()
		ck(nd > 0 && nd <= 4, "bad dimensions")
		for j := uint32(0); j < nd; j++ {
			d := c.u64()
			ck(d > 0, "zero dimension")
			t.shape = append(t.shape, d)
			t.n = mult(t.n, d)
		}
		t.typ, t.off = c.u32(), c.u64()
		h.t = append(h.t, t)
	}
	ck(h.align > 0 && h.align <= 4096 && (h.align&(h.align-1)) == 0, "bad alignment")
	h.start = (uint64(c.p) + h.align - 1) / h.align * h.align
	ranges := make([][2]uint64, 0, len(h.t))
	for _, t := range h.t {
		ck(t.off%h.align == 0, "unaligned data")
		end := add(add(h.start, t.off), payload(t))
		ck(end <= h.size, "data OOB")
		ranges = append(ranges, [2]uint64{h.start + t.off, end})
	}
	sort.Slice(ranges, func(i, j int) bool { return ranges[i][0] < ranges[j][0] })
	for i := 1; i < len(ranges); i++ {
		ck(ranges[i-1][1] <= ranges[i][0], "overlap")
	}
	return h
}
func payload(t tensor) uint64 {
	switch t.typ {
	case 0:
		return mult(t.n, 4)
	case 30:
		return mult(t.n, 2)
	case 8:
		ck(t.n%32 == 0 && t.shape[0]%32 == 0, "invalid Q8 shape")
		return mult(t.n/32, 34)
	}
	panic("bad tensor type")
}
func half(h uint16) float64 {
	s := 1.
	if h&0x8000 != 0 {
		s = -1
	}
	exp := int(h >> 10 & 31)
	m := float64(h & 1023)
	if exp == 0 {
		return s * math.Ldexp(m, -24)
	}
	ck(exp != 31, "nonfinite FP16 scale")
	return s * math.Ldexp(1+m/1024, exp-15)
}
func readAt(f *os.File, b []byte, p uint64) { _, e := f.ReadAt(b, int64(p)); err(e) }
func readFile(p string) *os.File            { f, e := os.Open(p); err(e); return f }
func audit(src, dst string) {
	a, b := readFile(src), readFile(dst)
	defer a.Close()
	defer b.Close()
	ha, hb := readH(a), readH(b)
	ck(len(ha.t) == len(hb.t) && ha.align == hb.align, "header shape mismatch")
	canon := func(k string) bool { return k == "general.file_type" || k == "general.quantization_version" }
	for k, v := range ha.meta {
		if !canon(k) {
			ck(bytes.Equal(v, hb.meta[k]), "metadata differs: "+k)
		}
	}
	for k := range hb.meta {
		if !canon(k) {
			_, ok := ha.meta[k]
			ck(ok, "unexpected metadata")
		}
	}
	oldkeys, newkeys := []string{}, []string{}
	for _, k := range ha.keys {
		if !canon(k) {
			oldkeys = append(oldkeys, k)
		}
	}
	for _, k := range hb.keys {
		if !canon(k) {
			newkeys = append(newkeys, k)
		}
	}
	ck(fmt.Sprint(oldkeys) == fmt.Sprint(newkeys), "metadata order differs")
	for k, w := range map[string]uint32{"general.file_type": 7, "general.quantization_version": 2} {
		v := hb.meta[k]
		ck(len(v) == 8 && le.Uint32(v) == 4 && le.Uint32(v[4:]) == w, "canonical metadata missing")
	}
	raw := make([]byte, 1<<20)
	q := make([]byte, 1<<20)
	var f32, bf, blocks uint64
	var err2, sig2, maxabs, maxRatio float64
	for i, t := range ha.t {
		u := hb.t[i]
		ck(t.name == u.name && fmt.Sprint(t.shape) == fmt.Sprint(u.shape), "tensor name/order/shape drift")
		p0, p1 := ha.start+t.off, hb.start+u.off
		if t.typ == 0 {
			ck(u.typ == 0, "F32 type drift")
			h := sha256.New()
			for rem := payload(t); rem > 0; {
				n := uint64(len(raw))
				if rem < n {
					n = rem
				}
				readAt(a, raw[:n], p0)
				readAt(b, q[:n], p1)
				ck(bytes.Equal(raw[:n], q[:n]), "F32 byte mismatch")
				h.Write(raw[:n])
				rem -= n
				p0 += n
				p1 += n
			}
			fmt.Printf("F32 %s SHA256=%x\n", t.name, h.Sum(nil))
			f32++
		} else {
			ck(t.typ == 30 && u.typ == 8 && len(t.shape) == 2, "invalid conversion")
			bf++
			for rem := payload(t); rem > 0; {
				n := uint64(len(raw))
				if rem < n {
					n = rem
				}
				readAt(a, raw[:n], p0)
				qn := n / 64 * 34
				readAt(b, q[:qn], p1)
				for j := uint64(0); j < n/64; j++ {
					r := raw[j*64 : j*64+64]
					z := q[j*34 : j*34+34]
					d := half(le.Uint16(z))
					ck(d >= 0, "negative scale")
					var maxv float64
					var vals [32]float64
					for k := 0; k < 32; k++ {
						x := float64(math.Float32frombits(uint32(le.Uint16(r[2*k:])) << 16))
						ck(!math.IsInf(x, 0) && !math.IsNaN(x), "source nonfinite")
						vals[k] = x
						if math.Abs(x) > maxv {
							maxv = math.Abs(x)
						}
					}
					// Independent analytical reference uses ideal real division and FP16 decoded scale.
					// Reference quantizer rounds FP32 intermediates, thus tolerate a one-code boundary
					// only where the ideal distance to a half integer is <=1e-4.
					ideal := maxv / 127
					ck(math.Abs(d-ideal) <= ideal/2048+math.Ldexp(1, -25), "scale error outside FP16 roundoff")
					for k, x := range vals {
						code := int8(z[2+k])
						ck(code != -128, "noncanonical code -128")
						wanted := 0.
						if ideal > 0 {
							wanted = math.Round(x / ideal)
						}
						if float64(code) != wanted {
							ck(math.Abs(float64(code)-wanted) == 1 && math.Abs(math.Abs(x/ideal-math.Trunc(x/ideal))-.5) <= 1e-4, "q8 code mismatch")
						}
						e := math.Abs(float64(code)*d - x)
						bound := d/2 + math.Abs(d-ideal)*127 + math.Ldexp(1, -24)
						ck(e <= bound+ideal*1e-4, "decode error outside block quant bound")
						err2 += e * e
						sig2 += x * x
						if e > maxabs {
							maxabs = e
						}
						if bound > 0 && e/bound > maxRatio {
							maxRatio = e / bound
						}
					}
					blocks++
				}
				rem -= n
				p0 += n
				p1 += qn
			}
			fmt.Printf("Q8 %s blocks=%d\n", t.name, t.n/32)
		}
	}
	fmt.Printf("AUDIT_PASS F32=%d Q8=%d blocks=%d maxabs=%.9g relL2=%.9g max_error_bound_ratio=%.9g\n", f32, bf, blocks, maxabs, math.Sqrt(err2/sig2), maxRatio)
}
func fixture(path string) {
	f, e := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	err(e)
	defer f.Close()
	var b bytes.Buffer
	u32 := func(x uint32) { err(binary.Write(&b, le, x)) }
	u64 := func(x uint64) { err(binary.Write(&b, le, x)) }
	str := func(s string) { u64(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	u32(3)
	u64(2)
	u64(3)
	str("general.architecture")
	u32(8)
	str("clip")
	str("fixture.array")
	u32(9)
	u32(4)
	u64(2)
	u32(0x11223344)
	u32(0x55667788)
	str("general.file_type")
	u32(4)
	u32(32)
	str("matrix")
	u32(2)
	u64(32)
	u64(3)
	u32(30)
	u64(0)
	str("bias")
	u32(1)
	u64(4)
	u32(0)
	u64(192)
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	for j := 0; j < 96; j++ {
		x := float32(0)
		if j >= 32 && j < 64 {
			x = float32(j - 48)
		} else if j >= 64 {
			x = float32(j-79) * 0.03125
		}
		if j == 63 {
			x = 127
		}
		if j == 32 {
			x = -127
		}
		err(binary.Write(&b, le, uint16(math.Float32bits(x)>>16)))
	}
	for _, x := range []uint32{0, 0x80000000, 0x3f800000, 0x12345678} {
		u32(x)
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	_, e = f.Write(b.Bytes())
	err(e)
}
func main() {
	if len(os.Args) == 3 && os.Args[1] == "fixture" {
		fixture(os.Args[2])
		return
	}
	ck(len(os.Args) == 3, "usage audit SOURCE CANDIDATE | audit fixture NEW_FILE")
	audit(os.Args[1], os.Args[2])
}
