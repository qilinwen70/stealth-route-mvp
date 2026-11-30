#!/usr/bin/env python3
"""Ryu 二层学习交换机，用于四路径拓扑连通性验证。"""

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet


class StealthController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mac_to_port = {}

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        self.install_static(datapath, parser, ofproto)

    def install_static(self, datapath, parser, ofproto):
        dpid = datapath.id
        # 拓扑端口约定：
        # s1(dpid=1): 1->h1, 2..5->m1..m4
        # s2(dpid=2): 1->h2, 2..5->m1..m4
        # m1..m4(dpid=3..6): 1->s1, 2->s2
        # 先用生成树：只走 m1，其余中间交换机不安装转发规则。
        if dpid == 1:
            rules = [(1, 2), (2, 1)]
            udp_paths = [(20001 + i, 2 + i) for i in range(4)]
        elif dpid == 2:
            rules = [(2, 1), (1, 2)]
            udp_paths = [(20001 + i, 1) for i in range(4)]
        elif dpid in (3, 4, 5, 6):
            rules = [(1, 2), (2, 1)]
            udp_paths = []
        else:
            rules = []
            udp_paths = []
        for in_port, out_port in rules:
            match = parser.OFPMatch(in_port=in_port)
            actions = [parser.OFPActionOutput(out_port)]
            inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
            mod = parser.OFPFlowMod(
                datapath=datapath,
                priority=10,
                match=match,
                instructions=inst,
            )
            datapath.send_msg(mod)
        for src_port, out_port in udp_paths:
            match = parser.OFPMatch(
                in_port=1 if dpid == 1 else 0,
                eth_type=0x0800,
                ip_proto=17,
                udp_src=src_port,
            ) if dpid == 1 else parser.OFPMatch(
                eth_type=0x0800,
                ip_proto=17,
                udp_src=src_port,
            )
            actions = [parser.OFPActionOutput(out_port)]
            inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
            mod = parser.OFPFlowMod(
                datapath=datapath,
                priority=20,
                match=match,
                instructions=inst,
            )
            datapath.send_msg(mod)

    def add_flow(self, datapath, priority, match, actions):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath, priority=priority, match=match, instructions=inst
        )
        datapath.send_msg(mod)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match["in_port"]
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]
        dst = eth.dst
        src = eth.src
        dpid = datapath.id
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src] = in_port
        out_port = self.mac_to_port[dpid].get(dst, ofproto.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]
        if out_port != ofproto.OFPP_FLOOD:
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst)
            self.add_flow(datapath, 1, match, actions)
        data = msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        datapath.send_msg(out)
