#!/usr/bin/env python3
"""
字节级把 GGUF 里所有 Q8_0 张量反量化为 F32，保留 metadata/tokenizer 一字不改。

用途：验证「SFT 后 Q8_0 再量化是否放大数字 token 的 logits 扰动」。
用 numpy 向量化 + 流式写出，避免一次性把全部 F32 驻留内存。
"""
import argparse, os, struct, sys
import numpy as np

F32 = 0
Q8_0 = 8
QK = 32


def read_str(buf, p):
    n = struct.unpack_from('<Q', buf, p)[0]
    p += 8
    return buf[p:p + n].decode('utf-8'), p + n


def skip_value(buf, p, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        return p + fixed[vtype]
    if vtype == 8:
        _, p = read_str(buf, p)
        return p
    if vtype == 9:
        etype = struct.unpack_from('<I', buf, p)[0]
        p += 4
        cnt = struct.unpack_from('<Q', buf, p)[0]
        p += 8
        if etype in fixed:
            return p + fixed[etype] * cnt
        if etype == 8:
            for _ in range(cnt):
                _, p = read_str(buf, p)
            return p
        raise ValueError(f'不支持的数组元素类型 {etype}')
    raise ValueError(f'不支持的 metadata 类型 {vtype}')


def dequant_q8_0(raw, n_elem):
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype='<f2').astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales[:, None]).astype('<f4').tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    args = ap.parse_args()

    with open(args.src, 'rb') as f:
        buf = f.read()
    assert buf[:4] == b'GGUF' and struct.unpack_from('<I', buf, 4)[0] == 3
    p = 8
    tensor_count, meta_count = struct.unpack_from('<QQ', buf, p)
    p += 16
    for _ in range(meta_count):
        _, p = read_str(buf, p)
        vtype = struct.unpack_from('<I', buf, p)[0]
        p += 4
        p = skip_value(buf, p, vtype)

    infos = []
    for _ in range(tensor_count):
        name, p = read_str(buf, p)
        ndim = struct.unpack_from('<I', buf, p)[0]
        p += 4
        dims = struct.unpack_from(f'<{ndim}Q', buf, p)
        p += 8 * ndim
        dtype_pos = p
        dtype = struct.unpack_from('<I', buf, p)[0]
        p += 4
        off_pos = p
        off = struct.unpack_from('<Q', buf, p)[0]
        p += 8
        n_elem = 1
        for d in dims:
            n_elem *= d
        infos.append({'name': name, 'dtype': dtype, 'dtype_pos': dtype_pos,
                      'off': off, 'off_pos': off_pos, 'n_elem': n_elem})
    tensor_info_end = p
    # GGUF v3 header 尾部 32 字节对齐；tensor offset 相对数据区起点（第一个常为 0）
    data_start = ((tensor_info_end + 31) // 32) * 32
    header = bytearray(buf[:data_start])
    del buf

    # 阶段1：纯算术算新 offset 并回填 header（dtype=F32, 新 offset）
    cur = 0
    for i in infos:
        while cur % 32:
            cur += 1
        i['new_off'] = cur
        cur += i['n_elem'] * 4
        struct.pack_into('<I', header, i['dtype_pos'], F32)
        struct.pack_into('<Q', header, i['off_pos'], i['new_off'])
    assert len(header) == data_start

    # 阶段2：先写 header，再按序流式写数据区（32 对齐）
    with open(args.src, 'rb') as src_f, open(args.dst, 'wb') as dst_f:
        dst_f.write(header)
        pos = len(header)
        converted = 0
        for i in infos:
            while pos % 32:
                dst_f.write(b'\x00')
                pos += 1
            assert pos - len(header) == i['new_off']
            src_f.seek(data_start + i['off'])
            if i['dtype'] == Q8_0:
                raw = src_f.read(i['n_elem'] // QK * 34)
                data = dequant_q8_0(raw, i['n_elem'])
                converted += 1
            elif i['dtype'] == F32:
                data = src_f.read(i['n_elem'] * 4)
            else:
                raise ValueError(f'不支持的 dtype {i["dtype"]} @ {i["name"]}')
            assert len(data) == i['n_elem'] * 4, f'{i["name"]} 长度不符'
            dst_f.write(data)
            pos += len(data)
    print(f'完成: {tensor_count} 张量，反量化 {converted} 个 Q8_0 → F32，'
          f'{os.path.getsize(args.src)/1e6:.0f}MB → {os.path.getsize(args.dst)/1e6:.0f}MB')


if __name__ == '__main__':
    main()
